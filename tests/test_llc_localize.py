import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

from app import tools_interface
from module.update import llc_localize


def _make_fake_game_dir(base: Path, local_version: int | None = 2026111901, with_font: bool = True) -> Path:
    game_dir = base / "Limbus Company"
    lang_root = game_dir / "LimbusCompany_Data" / "Lang"
    lang_root.mkdir(parents=True, exist_ok=True)
    if local_version is not None:
        llc_dir = lang_root / "LLC_zh-CN"
        info_dir = llc_dir / "Info"
        info_dir.mkdir(parents=True, exist_ok=True)
        (info_dir / "version.json").write_text(
            json.dumps({"version": local_version, "notice": ""}),
            encoding="utf-8",
        )
        (llc_dir / "stale_old_file.json").write_text("{}", encoding="utf-8")
        if with_font:
            context_dir = llc_dir / "Font" / "Context"
            title_dir = llc_dir / "Font" / "Title"
            context_dir.mkdir(parents=True, exist_ok=True)
            title_dir.mkdir(parents=True, exist_ok=True)
            (context_dir / "ChineseFont.ttf").write_bytes(b"fake-ttf-data")
    return game_dir


def _build_llc_zip(archive_path: Path, version: int, extra_members: dict[str, str] | None = None) -> None:
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr(
            "LimbusCompany_Data/Lang/LLC_zh-CN/Info/version.json",
            json.dumps({"version": version, "notice": ""}),
        )
        zf.writestr(
            "LimbusCompany_Data/Lang/LLC_zh-CN/UI.json",
            json.dumps({"title": f"v{version}"}, ensure_ascii=False),
        )
        if extra_members:
            for name, body in extra_members.items():
                zf.writestr(name, body)


class _DummyResponse:
    def __init__(self, json_data=None, content: bytes = b"", status_code: int = 200):
        self._json = json_data
        self._content = content
        self.status_code = status_code
        self.headers = {"Content-Length": str(len(content))} if content else {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json

    def iter_content(self, chunk_size: int = 65536):
        stream = io.BytesIO(self._content)
        while chunk := stream.read(chunk_size):
            yield chunk


def test_find_limbus_game_dir_from_vdf_and_config(tmp_path: Path):
    home = tmp_path / "home"
    steamapps = home / ".local" / "share" / "Steam" / "steamapps"
    steamapps.mkdir(parents=True)
    lib_root = tmp_path / "CustomLibrary"
    game_dir = _make_fake_game_dir(lib_root / "steamapps" / "common", local_version=2026111901)
    (steamapps / "libraryfolders.vdf").write_text(
        f'"libraryfolders"\n{{\n  "0"\n  {{\n    "path"\t\t"{lib_root}"\n  }}\n}}\n',
        encoding="utf-8",
    )

    # 通过 Steam libraryfolders.vdf 自动定位
    assert llc_localize.find_limbus_game_dir(configured_game_path="", home=home) == game_dir

    # 通过配置中的 exe 路径定位（父目录包含 LimbusCompany_Data）
    exe_path = game_dir / "LimbusCompany.exe"
    exe_path.write_text("", encoding="utf-8")
    assert llc_localize.find_limbus_game_dir(configured_game_path=str(exe_path), home=tmp_path / "empty_home") == game_dir
    assert llc_localize.find_limbus_game_dir(configured_game_path=str(game_dir), home=tmp_path / "empty_home") == game_dir
    assert llc_localize.find_limbus_game_dir(configured_game_path="", home=tmp_path / "empty_home") is None


def test_check_llc_update_primary_and_github_fallback(monkeypatch, tmp_path: Path):
    game_dir = _make_fake_game_dir(tmp_path, local_version=2026111901)

    # 1. zeroasso.top 主接口正常返回新版本
    def fake_get_primary(url, **_kw):
        assert url == llc_localize.ZEROASSO_VERSION_URL
        return _DummyResponse({"version": 2026112601, "notice": "test-notice"})

    monkeypatch.setattr(llc_localize.requests, "get", fake_get_primary)
    res = llc_localize.check_llc_update(game_dir=game_dir)
    assert res.local_version == 2026111901
    assert res.remote_version == 2026112601
    assert res.has_update is True
    assert res.notice == "test-notice"
    assert res.download_url.endswith("LimbusLocalize_2026112601.zip")

    # 2. zeroasso.top 异常时自动回退 GitHub Releases API
    def fake_get_fallback(url, **_kw):
        if url == llc_localize.ZEROASSO_VERSION_URL:
            raise ConnectionError("zeroasso down")
        return _DummyResponse(
            {
                "tag_name": "2026111901",
                "assets": [
                    {"name": "LimbusLocalize_2026111901.7z", "browser_download_url": "https://example.invalid/a.7z"},
                    {"name": "LimbusLocalize_2026111901.zip", "browser_download_url": "https://example.invalid/a.zip"},
                ],
            }
        )

    monkeypatch.setattr(llc_localize.requests, "get", fake_get_fallback)
    res_fb = llc_localize.check_llc_update(game_dir=game_dir)
    assert res_fb.remote_version == 2026111901
    assert res_fb.has_update is False
    assert res_fb.download_url == "https://example.invalid/a.zip"


def test_install_llc_update_clean_swap_preserves_config_and_skips_when_latest(monkeypatch, tmp_path: Path):
    game_dir = _make_fake_game_dir(tmp_path, local_version=2026111901)
    lang_root = game_dir / "LimbusCompany_Data" / "Lang"
    custom_cfg = {
        "lang": "LLC_zh-CN",
        "titleFont": "CustomTitle.ttf",
        "contextFont": "CustomBody.ttf",
        "samplingPointSize": 92,
        "padding": 8,
    }
    (lang_root / "config.json").write_text(json.dumps(custom_cfg), encoding="utf-8")

    zip_path = tmp_path / "pkg.zip"
    _build_llc_zip(zip_path, 2026112601)
    zip_bytes = zip_path.read_bytes()

    download_calls = []

    def fake_get(url, **_kw):
        if url == llc_localize.ZEROASSO_VERSION_URL:
            return _DummyResponse({"version": 2026112601, "notice": ""})
        download_calls.append(url)
        return _DummyResponse(content=zip_bytes)

    monkeypatch.setattr(llc_localize.requests, "get", fake_get)
    monkeypatch.setattr(llc_localize, "is_limbus_company_running", lambda: True)

    stages = []
    res = llc_localize.install_llc_update(
        game_dir=game_dir,
        progress_cb=lambda stage, pct: stages.append((stage, pct)),
    )
    assert res.updated is True
    assert res.previous_version == 2026111901
    assert res.installed_version == 2026112601
    assert res.game_running is True
    assert "重启游戏" in res.message
    assert llc_localize.read_local_llc_version(game_dir) == 2026112601
    # 旧版残留文件已被干净清除，自定义 config.json 原样保留
    assert not (lang_root / "LLC_zh-CN" / "stale_old_file.json").exists()
    assert (lang_root / "LLC_zh-CN" / "UI.json").exists()
    assert json.loads((lang_root / "config.json").read_text(encoding="utf-8")) == custom_cfg
    assert not list(lang_root.glob(".llc_update_*"))
    assert "downloading" in [s[0] for s in stages]
    assert "installing" in [s[0] for s in stages]

    # 再次运行检查（本地已是 2026112601）应跳过下载
    download_calls.clear()
    res_skip = llc_localize.install_llc_update(game_dir=game_dir, force=False)
    assert res_skip.updated is False
    assert download_calls == []

    # --force 模式应重新下载覆盖
    res_force = llc_localize.install_llc_update(game_dir=game_dir, force=True)
    assert res_force.updated is True
    assert len(download_calls) == 1


def test_install_llc_update_rejects_zip_slip_and_rolls_back_on_invalid_archive(monkeypatch, tmp_path: Path):
    game_dir = _make_fake_game_dir(tmp_path, local_version=2026111901)
    lang_root = game_dir / "LimbusCompany_Data" / "Lang"

    # 1. 包含路径穿越项的恶意 zip 应被拒绝，不破坏既有汉化目录
    evil_zip = tmp_path / "evil.zip"
    _build_llc_zip(evil_zip, 2026112601, extra_members={"../../evil.txt": "pwned"})
    evil_bytes = evil_zip.read_bytes()

    monkeypatch.setattr(
        llc_localize.requests,
        "get",
        lambda url, **_kw: _DummyResponse({"version": 2026112601})
        if url == llc_localize.ZEROASSO_VERSION_URL
        else _DummyResponse(content=evil_bytes),
    )

    with pytest.raises(ValueError, match="路径穿越"):
        llc_localize.install_llc_update(game_dir=game_dir)

    assert not (tmp_path / "evil.txt").exists()
    assert llc_localize.read_local_llc_version(game_dir) == 2026111901
    assert (lang_root / "LLC_zh-CN" / "stale_old_file.json").exists()

    # 2. 缺失 version.json 的无效压缩包也应中止且保留旧目录
    broken_zip = tmp_path / "broken.zip"
    with zipfile.ZipFile(broken_zip, "w") as zf:
        zf.writestr("random/readme.txt", "oops")
    broken_bytes = broken_zip.read_bytes()

    monkeypatch.setattr(
        llc_localize.requests,
        "get",
        lambda url, **_kw: _DummyResponse({"version": 2026112601})
        if url == llc_localize.ZEROASSO_VERSION_URL
        else _DummyResponse(content=broken_bytes),
    )

    with pytest.raises(RuntimeError, match="version.json"):
        llc_localize.install_llc_update(game_dir=game_dir)

    assert llc_localize.read_local_llc_version(game_dir) == 2026111901
    assert not list(lang_root.glob(".llc_update_*"))


def test_cli_check_command(monkeypatch, tmp_path: Path, capsys):
    game_dir = _make_fake_game_dir(tmp_path, local_version=2026111901)
    monkeypatch.setattr(
        llc_localize.requests,
        "get",
        lambda _url, **_kw: _DummyResponse({"version": 2026112601, "notice": "周年更新"}),
    )

    rc = llc_localize.main(["--check", "--game-dir", str(game_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "2026111901" in out
    assert "2026112601" in out
    assert "发现新版本" in out


def test_tools_interface_llc_update_card_and_silent_check(monkeypatch, tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    assert app is not None

    game_dir = _make_fake_game_dir(tmp_path, local_version=2026111901)
    monkeypatch.setattr(tools_interface, "find_limbus_game_dir", lambda configured_game_path=None: game_dir)
    monkeypatch.setattr(tools_interface.cfg, "game_path", str(game_dir))

    info_calls = []
    monkeypatch.setattr(
        tools_interface.BaseInfoBar,
        "success",
        classmethod(lambda cls, *a, **kw: info_calls.append(("success", kw.get("title"), kw.get("content")))),
    )
    monkeypatch.setattr(
        tools_interface.BaseInfoBar,
        "error",
        classmethod(lambda cls, *a, **kw: info_calls.append(("error", kw.get("title"), kw.get("content")))),
    )

    monkeypatch.setattr(
        tools_interface,
        "check_llc_update",
        lambda configured_game_path=None: llc_localize.LLCUpdateCheckResult(
            game_dir=game_dir,
            local_version=2026111901,
            remote_version=2026112601,
            notice="",
            has_update=True,
            download_url="https://example.invalid/pkg.zip",
        ),
    )

    def fake_install(configured_game_path=None, force=False, progress_cb=None):
        if progress_cb:
            progress_cb("checking", None)
            progress_cb("downloading", 50)
            progress_cb("installing", None)
        (game_dir / "LimbusCompany_Data" / "Lang" / "LLC_zh-CN" / "Info" / "version.json").write_text(
            json.dumps({"version": 2026112601, "notice": ""}),
            encoding="utf-8",
        )
        return llc_localize.LLCInstallResult(
            game_dir=game_dir,
            previous_version=2026111901,
            installed_version=2026112601,
            updated=True,
            game_running=False,
            message="零协会汉化包已更新：2026111901 → 2026112601",
        )

    monkeypatch.setattr(tools_interface, "install_llc_update", fake_install)

    widget = tools_interface.ToolsInterface()
    assert "2026111901" in widget.llc_localize_card.contentLabel.text()

    # 1. 启动静默检查应提示线上新版本并刷新卡片文案
    detected: list[SimpleNamespace] = []
    widget.start_llc_silent_check(lambda res: detected.append(res))
    assert widget._llc_silent_worker is not None
    widget._llc_silent_worker.wait(3000)
    app.processEvents()
    assert len(detected) == 1
    assert detected[0].remote_version == 2026112601
    assert "2026112601" in widget.llc_localize_card.contentLabel.text()

    # 2. 点击卡片一键更新并在完成后刷新本地版本显示
    widget.llc_localize_card.button.click()
    assert widget._llc_worker is not None
    widget._llc_worker.wait(3000)
    app.processEvents()
    assert widget.llc_localize_card.button.isEnabled() is True
    assert widget.llc_localize_card.button.text() == "检查更新"
    assert "2026112601" in widget.llc_localize_card.contentLabel.text()
    assert info_calls == [("success", "汉化更新完成", "零协会汉化包已更新：2026111901 → 2026112601")]

    widget.wait_llc_workers(1000)
    widget.close()


def test_main_window_llc_update_infobar_triggers_tools_update(tmp_path: Path):
    from PySide6.QtWidgets import QStackedWidget, QWidget
    from qfluentwidgets import PrimaryPushButton

    from app.my_app import MainWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    host = QWidget()
    host.resize(900, 600)
    pivot_calls = []
    started = []
    tools_page = QWidget(host)
    tools_page.setObjectName("tools_interface")
    tools_page.start_llc_update = lambda force=False: started.append(force)
    stack = QStackedWidget(host)
    stack.addWidget(tools_page)

    fake_window = SimpleNamespace(
        tr=lambda text: text,
        tools_interface=tools_page,
        pivot=SimpleNamespace(setCurrentItem=lambda key: pivot_calls.append(key)),
        stackedWidget=stack,
        findChild=host.findChild,
    )
    # 传入真实 QWidget 作为 BaseInfoBar 的 parent，验证 addWidget + show 与点击跳转
    result = llc_localize.LLCUpdateCheckResult(
        game_dir=tmp_path,
        local_version=2026111901,
        remote_version=2026112601,
        notice="",
        has_update=True,
        download_url="https://example.invalid/pkg.zip",
    )

    from app import my_app

    created_bars = []
    orig_infobar = my_app.BaseInfoBar

    class TrackingInfoBar(orig_infobar):
        def __init__(self, *args, **kwargs):
            # InfoBar.parent() 需要是 QWidget
            if kwargs.get("parent") is fake_window:
                kwargs["parent"] = host
            super().__init__(*args, **kwargs)
            created_bars.append(self)

    orig_attr = my_app.BaseInfoBar
    my_app.BaseInfoBar = TrackingInfoBar
    try:
        MainWindow._on_llc_update_available(fake_window, result)
    finally:
        my_app.BaseInfoBar = orig_attr

    assert len(created_bars) == 1
    bar = created_bars[0]
    btn = bar.findChild(PrimaryPushButton)
    assert btn is not None
    assert btn.text() == "立即更新"
    btn.click()
    app.processEvents()

    assert pivot_calls == ["tools_interface"]
    assert stack.currentWidget() is tools_page
    assert started == [False]
    host.close()


def test_install_llc_update_preserves_font_and_backup_font(monkeypatch, tmp_path: Path):
    game_dir = _make_fake_game_dir(tmp_path, local_version=2026111901, with_font=True)
    lang_root = game_dir / "LimbusCompany_Data" / "Lang"
    llc_dir = lang_root / "LLC_zh-CN"
    font_file = llc_dir / "Font" / "Context" / "ChineseFont.ttf"
    font_file.write_bytes(b"existing-custom-font")
    backup_dir = llc_dir / "BackupFont"
    backup_dir.mkdir(parents=True, exist_ok=True)
    (backup_dir / "ChineseFont.ttf.bak").write_bytes(b"backup-font")

    zip_path = tmp_path / "pkg.zip"
    _build_llc_zip(zip_path, 2026112801)
    zip_bytes = zip_path.read_bytes()

    requested_urls = []

    def fake_get(url, **_kw):
        requested_urls.append(url)
        if url == llc_localize.ZEROASSO_VERSION_URL:
            return _DummyResponse({"version": 2026112801, "notice": ""})
        return _DummyResponse(content=zip_bytes)

    monkeypatch.setattr(llc_localize.requests, "get", fake_get)
    monkeypatch.setattr(llc_localize, "is_limbus_company_running", lambda: False)

    res = llc_localize.install_llc_update(game_dir=game_dir)
    assert res.updated is True
    assert res.installed_version == 2026112801
    assert llc_localize.has_llc_font(game_dir) is True
    assert font_file.read_bytes() == b"existing-custom-font"
    assert (llc_dir / "Font" / "Title").is_dir()
    assert (llc_dir / "BackupFont" / "ChineseFont.ttf.bak").read_bytes() == b"backup-font"
    assert not (llc_dir / "stale_old_file.json").exists()
    assert llc_localize.GITHUB_FONT_7Z_URL not in requested_urls
    assert llc_localize.GITHUB_FONT_TTF_URL not in requested_urls


def test_install_llc_update_repairs_missing_font_without_redownloading_text(monkeypatch, tmp_path: Path):
    game_dir = _make_fake_game_dir(tmp_path, local_version=2026112801, with_font=False)
    lang_root = game_dir / "LimbusCompany_Data" / "Lang"
    (lang_root / "config.json").write_text(
        json.dumps(
            {
                "lang": "",
                "titleFont": "",
                "contextFont": "",
                "samplingPointSize": 88,
                "padding": 5,
            }
        ),
        encoding="utf-8",
    )

    requested_urls = []
    stages = []

    def fake_get(url, **_kw):
        requested_urls.append(url)
        if url == llc_localize.ZEROASSO_VERSION_URL:
            return _DummyResponse({"version": 2026112801, "notice": ""})
        if url == llc_localize.GITHUB_FONT_7Z_URL:
            raise ConnectionError("7z mirror unavailable")
        if url == llc_localize.GITHUB_FONT_TTF_URL:
            return _DummyResponse(content=b"ttf-binary-content")
        raise AssertionError(f"unexpected download url: {url}")

    monkeypatch.setattr(llc_localize.requests, "get", fake_get)
    monkeypatch.setattr(llc_localize, "is_limbus_company_running", lambda: False)

    res = llc_localize.install_llc_update(
        game_dir=game_dir,
        progress_cb=lambda stage, pct: stages.append((stage, pct)),
    )
    assert res.updated is True
    assert "字体包" in res.message
    assert llc_localize.has_llc_font(game_dir) is True
    assert (lang_root / "LLC_zh-CN" / "Font" / "Context" / "ChineseFont.ttf").read_bytes() == b"ttf-binary-content"
    assert (lang_root / "LLC_zh-CN" / "Font" / "Title").is_dir()
    cfg_data = json.loads((lang_root / "config.json").read_text(encoding="utf-8"))
    assert cfg_data["lang"] == "LLC_zh-CN"
    assert cfg_data["samplingPointSize"] == 88
    assert not any(url.endswith(".zip") for url in requested_urls)
    assert "downloading_font" in [s[0] for s in stages]
    assert not list(lang_root.glob(".llc_font_*"))


def test_install_llc_update_fresh_install_downloads_text_and_font(monkeypatch, tmp_path: Path):
    game_dir = _make_fake_game_dir(tmp_path, local_version=None)
    lang_root = game_dir / "LimbusCompany_Data" / "Lang"
    zip_path = tmp_path / "pkg.zip"
    _build_llc_zip(zip_path, 2026112801)
    zip_bytes = zip_path.read_bytes()

    requested_urls = []

    def fake_get(url, **_kw):
        requested_urls.append(url)
        if url == llc_localize.ZEROASSO_VERSION_URL:
            return _DummyResponse({"version": 2026112801, "notice": ""})
        if url == llc_localize.GITHUB_FONT_7Z_URL:
            return _DummyResponse(content=b"fake-7z-archive")
        if url.endswith("LimbusLocalize_2026112801.zip"):
            return _DummyResponse(content=zip_bytes)
        raise AssertionError(f"unexpected url: {url}")

    real_extract = llc_localize._extract_archive

    def fake_extract(archive_path: Path, dest_dir: Path) -> None:
        if archive_path.suffix.lower() == ".7z":
            ctx = dest_dir / "LimbusCompany_Data" / "Lang" / "LLC_zh-CN" / "Font" / "Context"
            ctx.mkdir(parents=True, exist_ok=True)
            (ctx / "ChineseFont.ttf").write_bytes(b"7z-font-bytes")
            return
        real_extract(archive_path, dest_dir)

    monkeypatch.setattr(llc_localize.requests, "get", fake_get)
    monkeypatch.setattr(llc_localize, "_extract_archive", fake_extract)
    monkeypatch.setattr(llc_localize.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    monkeypatch.setattr(llc_localize, "is_limbus_company_running", lambda: False)

    res = llc_localize.install_llc_update(game_dir=game_dir)
    assert res.updated is True
    assert res.previous_version is None
    assert res.installed_version == 2026112801
    assert "已同步补全中文字体包" in res.message
    assert llc_localize.read_local_llc_version(game_dir) == 2026112801
    assert (lang_root / "LLC_zh-CN" / "Font" / "Context" / "ChineseFont.ttf").read_bytes() == b"7z-font-bytes"
    assert (lang_root / "LLC_zh-CN" / "Font" / "Title").is_dir()
    assert json.loads((lang_root / "config.json").read_text(encoding="utf-8"))["lang"] == "LLC_zh-CN"
    assert llc_localize.GITHUB_FONT_7Z_URL in requested_urls


def test_cli_check_reports_missing_font(monkeypatch, tmp_path: Path, capsys):
    game_dir = _make_fake_game_dir(tmp_path, local_version=2026112801, with_font=False)
    monkeypatch.setattr(
        llc_localize.requests,
        "get",
        lambda _url, **_kw: _DummyResponse({"version": 2026112801, "notice": ""}),
    )

    rc = llc_localize.main(["--check", "--game-dir", str(game_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "中文字体: 缺失" in out
    assert "缺失中文字体包" in out
