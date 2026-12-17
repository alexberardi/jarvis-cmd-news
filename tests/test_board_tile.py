"""The headlines board tile: its declaration passes the SDK's check, and tile_data builds a list tile."""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from jarvis_command_sdk.board_tiles import tile_data_to_dict

_PATH = Path(__file__).resolve().parents[1] / "commands" / "get_news" / "command.py"
_spec = importlib.util.spec_from_file_location("news_command", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _feed(source: str, *entries: tuple[str, float]):
    return SimpleNamespace(
        feed=SimpleNamespace(title=source),
        entries=[SimpleNamespace(title=t, summary="", published_parsed=time.gmtime(ts)) for t, ts in entries],
    )


@pytest.fixture
def cmd():
    return mod.NewsCommand()


def test_the_declaration_passes_the_sdk_check(cmd):
    tiles = cmd.get_board_tiles()
    assert list(tiles) == ["headlines"]
    tile = tiles["headlines"]
    assert tile.shape == "list" and tile.refresh_seconds == 900
    assert tile.params[0].enum_values == mod._CATEGORIES
    assert tile.check_params({}) == {"category": "general"}


def test_the_tile_has_a_preview_for_the_store(cmd):
    preview = cmd.get_tile_preview(cmd.get_board_tiles()["headlines"])
    assert len(preview["rows"]) == 5 and preview["more"] == 7


def test_tile_data_lists_the_newest_headlines(cmd):
    now = time.time()
    feeds = {
        "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml": _feed("NYT > Technology", ("Older story", now - 3 * 3600)),
        "https://feeds.arstechnica.com/arstechnica/index": _feed("Ars Technica", ("Newest story", now - 20 * 60)),
    }
    with patch.object(mod.feedparser, "parse", side_effect=lambda url: feeds[url]):
        tile = cmd.tile_data("headlines", {"category": "tech"}, MagicMock())
    d = tile_data_to_dict(cmd.get_board_tiles()["headlines"], tile, cmd.command_name, set())
    assert d["rows"] == [
        {"title": "Newest story", "subtitle": "Ars Technica · 20m ago", "icon": "newspaper-variant"},
        {"title": "Older story", "subtitle": "NYT > Technology · 3h ago", "icon": "newspaper-variant"},
    ]


def test_every_feed_failing_is_the_tiles_error(cmd):
    with patch.object(mod.feedparser, "parse", side_effect=OSError("offline")):
        with pytest.raises(ValueError, match="No headlines"):
            cmd.tile_data("headlines", {"category": "general"}, MagicMock())


@pytest.mark.parametrize("ago,text", [(0, "just now"), (5 * 60, "5m ago"), (2 * 3600, "2h ago"), (3 * 86400, "3d ago")])
def test_age(ago, text):
    assert mod._age(int(time.time()) - ago) == text
    assert mod._age(0) == ""
