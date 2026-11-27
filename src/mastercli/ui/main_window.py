from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mastercli.guardrails.sanitizer import SanitizeResult, sanitize_recipe_text
from mastercli.metering.analyzer import build_pass2_qc_prompt
from mastercli.schemas.compat import dump_model
from mastercli.workflow.codec_sim import format_codec_check_banner

DARK_QSS = """
QMainWindow, QWidget { background-color: #1E1E24; color: #EAEAF0; font-family: 'Segoe UI', sans-serif; font-size: 13px; }
QLineEdit, QPlainTextEdit, QComboBox { background-color: #2A2A32; border: 1px solid #3E3E4A; border-radius: 6px; padding: 6px 8px; color: #F5F5FA; }
QPushButton { background-color: #3B82F6; color: white; border: none; border-radius: 6px; padding: 7px 14px; font-weight: 600; }
QPushButton:hover { background-color: #2563EB; }
QPushButton:disabled { background-color: #3A3A46; color: #7A7A8C; }
QPushButton#secondary { background-color: #343442; color: #E2E2EC; }
QPushButton#secondary:hover { background-color: #444456; }
QFrame#card { background-color: #26262F; border: 1px solid #3A3A48; border-radius: 8px; padding: 8px; }
QFrame#errorBar { background-color: #451A1A; border: 1px solid #EF4444; border-radius: 6px; padding: 6px; }
QTabWidget::pane { border: 1px solid #3A3A48; border-radius: 6px; background: #23232B; }
QTabBar::tab { background: #2A2A32; color: #B4B4C4; padding: 7px 14px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; }
QTabBar::tab:selected { background: #3B82F6; color: white; font-weight: 600; }
QProgressBar { background: #2A2A32; border: 1px solid #3E3E4A; border-radius: 6px; text-align: center; height: 22px; }
QProgressBar::chunk { background-color: #10B981; border-radius: 5px; }
"""

TARGETS = [
    ("Streaming (-14 LUFS)", -14.0),
    ("Apple Music (-16 LUFS)", -16.0),
    ("Club / EDM (-9 LUFS)", -9.0),
    ("Acoustic (-15 LUFS)", -15.0),
]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AI Master Studio")
        self.resize(940, 680)
        self.setAcceptDrops(True)

        self.process: QProcess | None = None
        self.current_prompt_text: str = ""
        self.current_recipe: SanitizeResult | None = None
        self.last_error_text: str = ""
        self.last_qc_json: str = ""

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 16, 16, 16)

        # Row 1: Input WAV
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("1. WAV File Path:"))
        self.wav_input = QLineEdit()
        self.wav_input.setPlaceholderText("Drag & drop a .wav mix here or click Browse File...")
        self.wav_input.textChanged.connect(self._update_button_states)
        r1.addWidget(self.wav_input, 1)

        self.target_combo = QComboBox()
        for label, val in TARGETS:
            self.target_combo.addItem(label, val)
        r1.addWidget(self.target_combo)

        btn_browse_wav = QPushButton("Browse File")
        btn_browse_wav.setObjectName("secondary")
        btn_browse_wav.clicked.connect(self._browse_wav)
        r1.addWidget(btn_browse_wav)

        self.btn_analyze = QPushButton("Analyze")
        self.btn_analyze.clicked.connect(self._run_analyze)
        r1.addWidget(self.btn_analyze)
        layout.addLayout(r1)

        # Row 1b: Optional Reference WAV for 8-band spectral matching
        r1_ref = QHBoxLayout()
        r1_ref.addWidget(QLabel("   Reference WAV (Optional):"))
        self.ref_wav_input = QLineEdit()
        self.ref_wav_input.setPlaceholderText("Optional reference track .wav for 8-band spectral delta (--ref)...")
        r1_ref.addWidget(self.ref_wav_input, 1)

        btn_browse_ref = QPushButton("Browse Ref")
        btn_browse_ref.setObjectName("secondary")
        btn_browse_ref.clicked.connect(self._browse_ref_wav)
        r1_ref.addWidget(btn_browse_ref)

        btn_clear_ref = QPushButton("Clear")
        btn_clear_ref.setObjectName("secondary")
        btn_clear_ref.clicked.connect(self.ref_wav_input.clear)
        r1_ref.addWidget(btn_clear_ref)
        layout.addLayout(r1_ref)

        # Row 2: Analysis JSON
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("2. Analysis JSON:"))
        self.analysis_input = QLineEdit()
        self.analysis_input.setReadOnly(True)
        self.analysis_input.setPlaceholderText("Generated analysis.v1.json path...")
        r2.addWidget(self.analysis_input, 1)

        self.btn_copy_analysis = QPushButton("Copy Json File")
        self.btn_copy_analysis.setToolTip("Copies ready-to-paste AI prompt + analysis.v1 JSON")
        self.btn_copy_analysis.clicked.connect(self._copy_analysis_prompt)
        r2.addWidget(self.btn_copy_analysis)
        layout.addLayout(r2)

        # Row 3: AI Recipe JSON
        r3 = QHBoxLayout()
        r3.addWidget(QLabel("3. AI Json File:"))
        self.recipe_input = QLineEdit()
        self.recipe_input.setPlaceholderText("Browse a recipe.json or click Paste JSON from AI chat...")
        r3.addWidget(self.recipe_input, 1)

        btn_browse_recipe = QPushButton("Browse File")
        btn_browse_recipe.setObjectName("secondary")
        btn_browse_recipe.clicked.connect(self._browse_recipe)
        r3.addWidget(btn_browse_recipe)

        btn_paste_recipe = QPushButton("Paste JSON")
        btn_paste_recipe.setObjectName("secondary")
        btn_paste_recipe.clicked.connect(self._paste_recipe_from_clipboard)
        r3.addWidget(btn_paste_recipe)

        self.btn_process = QPushButton("Process")
        self.btn_process.clicked.connect(self._run_process)
        r3.addWidget(self.btn_process)
        layout.addLayout(r3)

        # Inline Error Bar (hidden by default)
        self.error_bar = QFrame()
        self.error_bar.setObjectName("errorBar")
        self.error_bar.setVisible(False)
        eb_layout = QHBoxLayout(self.error_bar)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        eb_layout.addWidget(self.error_label, 1)
        btn_copy_err = QPushButton("Copy Error for AI")
        btn_copy_err.clicked.connect(self._copy_error_for_ai)
        eb_layout.addWidget(btn_copy_err)
        layout.addWidget(self.error_bar)

        # Center Panel: 3 Tabs
        self.tabs = QTabWidget()

        # Tab 1: Formatted Mastering Chain Cards
        self.chain_scroll = QScrollArea()
        self.chain_scroll.setWidgetResizable(True)
        self.chain_container = QWidget()
        self.chain_layout = QVBoxLayout(self.chain_container)
        self.chain_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.chain_scroll.setWidget(self.chain_container)
        self.tabs.addTab(self.chain_scroll, "Mastering Chain")

        # Tab 2: Raw JSON Editor
        raw_tab = QWidget()
        raw_layout = QVBoxLayout(raw_tab)
        self.raw_json_edit = QPlainTextEdit()
        self.raw_json_edit.setPlaceholderText("Paste or edit AI recipe.v1 JSON here...")
        raw_layout.addWidget(self.raw_json_edit, 1)
        btn_revalidate = QPushButton("Validate Raw JSON")
        btn_revalidate.setObjectName("secondary")
        btn_revalidate.clicked.connect(lambda: self._load_recipe_text(self.raw_json_edit.toPlainText()))
        raw_layout.addWidget(btn_revalidate)
        self.tabs.addTab(raw_tab, "Raw JSON")

        # Tab 3: QC Report
        qc_tab = QWidget()
        qc_layout = QVBoxLayout(qc_tab)
        self.codec_check_label = QLabel("AAC/MP3 Codec Check: Pending")
        self.codec_check_label.setStyleSheet(
            "background-color: #2A2A32; border: 1px solid #3E3E4A; border-radius: 6px; "
            "padding: 7px 10px; font-weight: 600; color: #B4B4C4;"
        )
        qc_layout.addWidget(self.codec_check_label)
        self.qc_text = QPlainTextEdit()
        self.qc_text.setReadOnly(True)
        self.qc_text.setPlaceholderText("Post-master QC metrics will appear here after Process finishes...")
        qc_layout.addWidget(self.qc_text, 1)
        self.btn_copy_qc = QPushButton("Copy QC Delta for Pass 2")
        self.btn_copy_qc.setObjectName("secondary")
        self.btn_copy_qc.clicked.connect(self._copy_qc_delta)
        qc_layout.addWidget(self.btn_copy_qc)
        self.tabs.addTab(qc_tab, "QC Report")

        layout.addWidget(self.tabs, 1)

        # Row 4: Final Result Output + Progress + Dry A/B Toggle + Open Folder
        r4 = QHBoxLayout()
        r4.addWidget(QLabel("4. Final Result Output:"))
        self.output_path_edit = QLineEdit()
        self.output_path_edit.setReadOnly(True)
        self.output_path_edit.setPlaceholderText("Mastered WAV path will appear here...")
        r4.addWidget(self.output_path_edit, 1)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        r4.addWidget(self.progress, 1)

        self.chk_export_dry = QCheckBox("Export Loudness-Matched Dry")
        self.chk_export_dry.setToolTip("Also writes a loudness-matched dry WAV alongside the master for fair A/B comparison")
        r4.addWidget(self.chk_export_dry)

        self.chk_export_plots = QCheckBox("Export QC Plots")
        self.chk_export_plots.setToolTip("Export dark-theme PNG charts (spectrum_compare, lufs_timeline, goniometer) to the output folder")
        r4.addWidget(self.chk_export_plots)

        self.btn_open_folder = QPushButton("Open Folder")
        self.btn_open_folder.setObjectName("secondary")
        self.btn_open_folder.clicked.connect(self._open_output_folder)
        r4.addWidget(self.btn_open_folder)
        layout.addLayout(r4)

        self._update_button_states()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if p.lower().endswith((".wav", ".aiff", ".flac")):
                self.wav_input.setText(p)
                break
            if p.lower().endswith(".json"):
                self.recipe_input.setText(p)
                self._load_recipe_text(Path(p).read_text(encoding="utf-8"))
                break

    def _update_button_states(self) -> None:
        has_wav = bool(self.wav_input.text().strip()) and Path(self.wav_input.text().strip()).exists()
        self.btn_analyze.setEnabled(has_wav)
        self.btn_copy_analysis.setEnabled(bool(self.current_prompt_text))
        self.btn_process.setEnabled(has_wav and self.current_recipe is not None)
        self.btn_open_folder.setEnabled(bool(self.output_path_edit.text().strip()))
        self.btn_copy_qc.setEnabled(bool(self.last_qc_json))

    def _browse_wav(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Mix Audio", "", "Audio (*.wav *.aiff *.flac)")
        if path:
            self.wav_input.setText(path)

    def _browse_ref_wav(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Reference Audio", "", "Audio (*.wav *.aiff *.flac)")
        if path:
            self.ref_wav_input.setText(path)

    def _browse_recipe(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select AI Recipe JSON", "", "JSON (*.json)")
        if path:
            self.recipe_input.setText(path)
            self._load_recipe_text(Path(path).read_text(encoding="utf-8"))

    def _paste_recipe_from_clipboard(self) -> None:
        text = QApplication.clipboard().text()
        self.recipe_input.setText("<Pasted from Clipboard>")
        self._load_recipe_text(text)

    def _load_recipe_text(self, raw_text: str) -> None:
        self.raw_json_edit.setPlainText(raw_text)
        try:
            res = sanitize_recipe_text(raw_text)
            self.current_recipe = res
            self.error_bar.setVisible(False)
            self.last_error_text = ""
            self._render_chain_cards(res)
            self.tabs.setCurrentIndex(0)
        except Exception as exc:
            self.current_recipe = None
            self.last_error_text = str(exc)
            self.error_label.setText(f"Recipe Error: {exc}")
            self.error_bar.setVisible(True)
        self._update_button_states()

    def _render_chain_cards(self, res: SanitizeResult) -> None:
        while self.chain_layout.count():
            item = self.chain_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if res.recipe.rationale:
            rat = QLabel(f"AI Rationale: {res.recipe.rationale}")
            rat.setWordWrap(True)
            rat.setStyleSheet("color: #93C5FD; margin-bottom: 6px;")
            self.chain_layout.addWidget(rat)

        if res.warnings:
            warn = QLabel("Guardrail Adjustments:\n• " + "\n• ".join(res.warnings))
            warn.setWordWrap(True)
            warn.setStyleSheet("color: #FBBF24; background: #3B2F12; padding: 8px; border-radius: 6px;")
            self.chain_layout.addWidget(warn)

        for idx, mod in enumerate(res.recipe.chain, start=1):
            card = QFrame()
            card.setObjectName("card")
            c_lay = QVBoxLayout(card)
            head = QHBoxLayout()
            title = QLabel(f"Step {idx}: {mod.module.upper()}")
            title.setStyleSheet("font-weight: 700; font-size: 14px;")
            head.addWidget(title)
            head.addStretch(1)

            chk = QCheckBox("Active")
            chk.setChecked(not mod.bypass)
            if mod.module == "limiter":
                chk.setEnabled(False)
            else:
                chk.toggled.connect(lambda checked, m=mod: setattr(m, "bypass", not checked))
            head.addWidget(chk)
            c_lay.addLayout(head)

            params_lbl = QLabel(json.dumps(dump_model(mod.params), indent=2))
            params_lbl.setStyleSheet("font-family: Consolas, monospace; color: #C8C8D8;")
            c_lay.addWidget(params_lbl)
            self.chain_layout.addWidget(card)

    def _start_worker(self, args: list[str], on_result) -> None:
        self.progress.setVisible(True)
        self.progress.setValue(5)
        self.output_path_edit.setVisible(False)
        self.btn_analyze.setEnabled(False)
        self.btn_process.setEnabled(False)

        self.process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        src_root = str(Path(__file__).resolve().parents[2])
        existing_py = env.value("PYTHONPATH", "")
        env.insert("PYTHONPATH", f"{src_root}{os.pathsep}{existing_py}" if existing_py else src_root)
        self.process.setProcessEnvironment(env)
        pending = bytearray()
        saw_terminal_event = False
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

        def handle_stdout() -> None:
            nonlocal saw_terminal_event
            if not self.process:
                return
            pending.extend(bytes(self.process.readAllStandardOutput()))
            while b"\n" in pending:
                end = pending.index(b"\n")
                line = bytes(pending[:end]).decode("utf-8", errors="replace")
                del pending[:end + 1]
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("event") == "progress":
                    self.progress.setValue(int(msg.get("pct", 0)))
                    self.progress.setFormat(msg.get("message", "Working..."))
                elif msg.get("event") == "result":
                    saw_terminal_event = True
                    on_result(msg)
                elif msg.get("event") == "error":
                    saw_terminal_event = True
                    self.last_error_text = msg.get("message", "Unknown worker error")
                    self.error_label.setText(self.last_error_text)
                    self.error_bar.setVisible(True)

        def handle_finished(exit_code: int = 0, exit_status: QProcess.ExitStatus = QProcess.ExitStatus.NormalExit) -> None:
            handle_stdout()
            is_crash = (
                exit_status == QProcess.ExitStatus.CrashExit
                or exit_code < 0
                or exit_code >= 0x80000000
                or (exit_code != 0 and not saw_terminal_event)
            )
            if is_crash and args and args[0] == "master" and "--no-vst3" not in args:
                retry_args = [*args, "--no-vst3", "--vst3-crash-recovered"]
                self._start_worker(retry_args, on_result)
                return
            if is_crash and not saw_terminal_event:
                self.last_error_text = f"Worker subprocess terminated unexpectedly (exit code {exit_code})."
                self.error_label.setText(self.last_error_text)
                self.error_bar.setVisible(True)
            self.progress.setVisible(False)
            self.output_path_edit.setVisible(True)
            self._update_button_states()

        self.process.readyReadStandardOutput.connect(handle_stdout)
        self.process.finished.connect(handle_finished)
        self.process.start(sys.executable, ["-m", "mastercli.core.worker", *args])

    def _run_analyze(self) -> None:
        wav = self.wav_input.text().strip()
        target_lufs = float(self.target_combo.currentData())
        out_json = str(Path(wav).with_suffix(".analysis.v1.json"))

        def on_done(msg: dict) -> None:
            self.analysis_input.setText(msg["analysis_path"])
            self.current_prompt_text = Path(msg["prompt_path"]).read_text(encoding="utf-8")

        worker_args = ["analyze", wav, "--target-lufs", str(target_lufs), "--out", out_json]
        ref_wav = self.ref_wav_input.text().strip()
        if ref_wav and Path(ref_wav).exists():
            worker_args.extend(["--ref", ref_wav])
        self._start_worker(worker_args, on_done)

    def _run_process(self) -> None:
        if not self.current_recipe:
            return
        wav = self.wav_input.text().strip()
        with tempfile.NamedTemporaryFile(prefix="ai_master_recipe_", suffix=".json", delete=False) as handle:
            tmp = Path(handle.name)
        tmp.write_text(json.dumps(dump_model(self.current_recipe.recipe), indent=2), encoding="utf-8")

        def on_done(msg: dict) -> None:
            self.output_path_edit.setText(msg["output_wav"])
            self.last_qc_json = json.dumps(msg["qc"], indent=2)
            self.qc_text.setPlainText(self.last_qc_json)
            self._update_codec_check_banner(msg["qc"].get("codec_check"))
            self.tabs.setCurrentIndex(2)

        worker_args = ["master", wav, "--recipe", str(tmp)]
        if self.chk_export_dry.isChecked():
            worker_args.append("--export-dry-ab")
        if self.chk_export_plots.isChecked():
            worker_args.append("--plots")
        self._start_worker(worker_args, on_done)
        self.process.finished.connect(lambda *_: tmp.unlink(missing_ok=True))

    def _update_codec_check_banner(self, codec_check: dict | None) -> None:
        text, status = format_codec_check_banner(codec_check)
        self.codec_check_label.setText(text)
        if status == "PASS":
            style = (
                "background-color: #133929; border: 1px solid #10B981; border-radius: 6px; "
                "padding: 7px 10px; font-weight: 600; color: #6EE7B7;"
            )
        elif status == "WARN":
            style = (
                "background-color: #3B2F12; border: 1px solid #F59E0B; border-radius: 6px; "
                "padding: 7px 10px; font-weight: 600; color: #FDE68A;"
            )
        else:
            style = (
                "background-color: #2A2A32; border: 1px solid #3E3E4A; border-radius: 6px; "
                "padding: 7px 10px; font-weight: 600; color: #B4B4C4;"
            )
        self.codec_check_label.setStyleSheet(style)

    def _copy_analysis_prompt(self) -> None:
        QApplication.clipboard().setText(self.current_prompt_text)

    def _copy_error_for_ai(self) -> None:
        msg = (
            "The recipe.v1 JSON failed validation with this error. "
            "Please fix it and return ONLY valid recipe.v1 JSON:\n\n" + self.last_error_text
        )
        QApplication.clipboard().setText(msg)

    def _copy_qc_delta(self) -> None:
        prev = dump_model(self.current_recipe.recipe) if self.current_recipe else None
        msg = build_pass2_qc_prompt(self.last_qc_json, previous_recipe=prev)
        QApplication.clipboard().setText(msg)

    def _open_output_folder(self) -> None:
        out = Path(self.output_path_edit.text().strip())
        folder = str(out.parent if out.is_file() else out)
        if sys.platform == "win32":
            os.startfile(folder)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])


def launch() -> None:
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    launch()
