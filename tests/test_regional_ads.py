import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend import app as app_module
from backend.analytics_geo import PREFECTURES_BY_CODE
from backend.analytics_store import AnalyticsStore
from backend.regional_ads import PREFECTURE_REGIONS, infer_region, normalize_ads, select_ad, select_ads
from backend.room_settings_persistence import load_room_settings


NOW = datetime(2026, 9, 22, 3, 0, tzinfo=timezone.utc)
ROOT = Path(__file__).resolve().parents[1]


def ad(ad_id: str, regions: list[str], **changes: object) -> dict:
    result = {
        "id": ad_id,
        "title": ad_id,
        "message": "本文",
        "url": "https://example.com/",
        "regions": regions,
        "starts_at": "2026-09-22T00:00:00+00:00",
        "ends_at": "2026-09-23T00:00:00+00:00",
        "enabled": True,
    }
    result.update(changes)
    return result


def test_every_prefecture_is_assigned_and_edge_headers_select_region() -> None:
    assert set(PREFECTURE_REGIONS) == set(PREFECTURES_BY_CODE.values())
    assert infer_region({"cf-ipcountry": "JP", "cf-region-code": "JP-13"}) == "関東"
    assert infer_region({"cf-ipcountry": "JP", "cf-region-code": "JP-27"}) == "関西"
    assert infer_region({"cf-ipcountry": "US", "cf-region-code": "JP-13"}) == ""
    assert infer_region({}) == ""


def test_regional_ad_takes_priority_and_unknown_location_uses_common_ad() -> None:
    ads = normalize_ads([ad("common-ad", []), ad("kanto-ad", ["関東"])])
    assert select_ad(ads, "関東", now=NOW)["id"] == "kanto-ad"
    assert select_ad(ads, "関西", now=NOW)["id"] == "common-ad"
    assert select_ad(ads, "", now=NOW)["id"] == "common-ad"
    assert select_ad(ads, "関東", now=datetime(2026, 9, 24, tzinfo=timezone.utc)) is None


def test_carousel_selects_up_to_three_regional_ads_before_common_ads() -> None:
    ads = normalize_ads([
        ad("common-01", []),
        ad("kanto-01", ["関東"]),
        ad("common-02", []),
        ad("kanto-02", ["関東"]),
    ])
    assert [item["id"] for item in select_ads(ads, "関東", now=NOW)] == [
        "kanto-01", "kanto-02", "common-01",
    ]
    assert [item["id"] for item in select_ads(ads, "関西", now=NOW)] == [
        "common-01", "common-02",
    ]


def test_regional_ads_can_target_public_rooms_and_score_attack_separately() -> None:
    ads = normalize_ads([
        ad("public-ad", ["関東"], surfaces=["public_room"]),
        ad("score-ad", ["関東"], surfaces=["score_attack"]),
    ])
    assert select_ad(ads, "関東", surface="public_room", now=NOW)["id"] == "public-ad"
    assert select_ad(ads, "関東", surface="score_attack", now=NOW)["id"] == "score-ad"
    assert select_ad(ads, "関東", surface="unknown", now=NOW) is None


def test_existing_regional_ads_default_to_public_rooms() -> None:
    normalized = normalize_ads([ad("public-ad", [])])
    assert normalized[0]["surfaces"] == ["public_room"]
    assert normalized[0]["priority"] == "normal"
    assert normalized[0]["hidden_from_list"] is False
    assert select_ad(normalized, "", surface="score_attack", now=NOW) is None


def test_regional_ad_background_theme_defaults_and_validation() -> None:
    normalized = normalize_ads([
        ad("theme-default", []),
        ad("theme-blue", [], background_theme="blue"),
    ])
    assert normalized[0]["background_theme"] == "standard"
    assert normalized[1]["background_theme"] == "blue"
    with pytest.raises(HTTPException) as error:
        normalize_ads([ad("theme-invalid", [], background_theme="black")])
    assert error.value.status_code == 400
    assert "背景色" in error.value.detail


def test_overlapping_ads_use_priority_then_location_then_registration_order() -> None:
    ads = normalize_ads([
        ad("normal-common", [], ends_at=None),
        ad("normal-local", ["関東"], ends_at=None),
        ad("first-high-local", ["関東"], priority="high"),
        ad("high-common", [], priority="high"),
        ad("second-high-local", ["関東"], priority="high", hidden_from_list=True),
        ad("low-local", ["関東"], priority="low"),
        ad("high-other", ["関西"], priority="high"),
    ])
    assert [item["id"] for item in select_ads(ads, "関東", now=NOW)] == [
        "first-high-local", "second-high-local", "high-common",
    ]
    assert [item["id"] for item in select_ads(ads, "", now=NOW)] == ["high-common", "normal-common"]
    ads[2]["enabled"] = False
    assert [item["id"] for item in select_ads(ads, "関東", now=NOW)] == [
        "second-high-local", "high-common", "normal-local",
    ]
    assert [item["id"] for item in select_ads(ads, "関東", now=NOW + timedelta(days=2))] == [
        "normal-local", "normal-common",
    ]
    assert select_ads(ads, "関東", now=NOW - timedelta(days=2)) == []


def test_unlimited_end_must_be_explicit_and_priority_is_validated() -> None:
    source = ad("valid-ad", [], ends_at=None)
    assert normalize_ads([source])[0]["ends_at"] is None
    for invalid in (dict(source, ends_at=""), dict(source, priority=[]), dict(source, priority="urgent")):
        with pytest.raises(HTTPException) as error:
            normalize_ads([invalid])
        assert error.value.status_code == 400
    del source["ends_at"]
    with pytest.raises(HTTPException):
        normalize_ads([source])


def test_invalid_region_payload_is_rejected_cleanly() -> None:
    with pytest.raises(HTTPException) as error:
        normalize_ads([ad("broken-ad", [["関東"]])])
    assert error.value.status_code == 400
    with pytest.raises(HTTPException) as error:
        normalize_ads([ad("broken-ad", ["関東"], surfaces=["score_attack", "unknown"])])
    assert error.value.status_code == 400


def test_admin_save_persists_and_public_endpoint_uses_region(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "REGIONAL_AD_SETTINGS", [])
    monkeypatch.setattr(app_module, "REGIONAL_AD_POSITION", "top")
    monkeypatch.setattr(app_module, "ROOM_SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(app_module, "_require_site_admin", lambda _request: None)
    monkeypatch.setattr(app_module, "ANALYTICS_STORE", AnalyticsStore(tmp_path / "analytics.sqlite3"))
    request = Request({"type": "http", "method": "GET", "path": "/api/regional-ad", "headers": [(b"cf-ipcountry", b"JP"), (b"cf-region-code", b"JP-13")], "query_string": b""})
    now = datetime.now(timezone.utc)
    period = {"starts_at": (now - timedelta(days=1)).isoformat(), "ends_at": (now + timedelta(days=1)).isoformat()}
    saved = app_module.admin_update_regional_ads(request, {
        "ads": [
            ad("common-ad", [], **period),
            ad("kanto-ad", ["関東"], background_theme="blue", **period),
        ],
        "position": "bottom",
    })
    assert len(saved["ads"]) == 2
    assert saved["position"] == "bottom"
    persisted = load_room_settings(app_module.ROOM_SETTINGS_PATH)[app_module.LOBBY_SETTINGS_STORAGE_KEY]
    assert len(persisted["regional_ads"]) == 2
    assert persisted["regional_ad_position"] == "bottom"
    response = app_module.public_regional_ad(request)
    assert response.headers["cache-control"] == "no-store"
    assert b'"id":"kanto-ad"' in response.body
    assert b'"background_theme":"blue"' in response.body
    assert b'"ads":[' in response.body
    assert b'"position":"bottom"' in response.body
    app_module.REGIONAL_AD_SETTINGS[:] = []
    app_module.REGIONAL_AD_POSITION = "top"
    app_module._apply_lobby_management_settings(persisted)
    assert len(app_module.REGIONAL_AD_SETTINGS) == 2
    assert app_module.REGIONAL_AD_POSITION == "bottom"


def test_admin_can_hide_restore_and_stop_ads_independently(tmp_path, monkeypatch) -> None:
    start = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    ads = normalize_ads([ad("first-ad", [], starts_at=start, ends_at=None, priority="high"),
                         ad("second-ad", [], starts_at=start, ends_at=None)])
    monkeypatch.setattr(app_module, "REGIONAL_AD_SETTINGS", ads)
    monkeypatch.setattr(app_module, "REGIONAL_AD_POSITION", "bottom")
    monkeypatch.setattr(app_module, "ROOM_SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(app_module, "ANALYTICS_STORE", AnalyticsStore(tmp_path / "analytics.sqlite3"))
    request = Request({"type": "http", "headers": []})
    change = app_module.RegionalAdActionRequest
    with pytest.raises(HTTPException) as error:
        app_module.admin_regional_ad_action(change(action="hide", ad_ids=["first-ad"]), request)
    assert error.value.status_code == 401
    monkeypatch.setattr(app_module, "_require_site_admin", lambda _request: None)
    saved = app_module.admin_regional_ad_action(change(action="hide", ad_ids=["first-ad", "second-ad"]), request)
    assert all(item["enabled"] and item["hidden_from_list"] for item in saved["ads"])
    assert saved["position"] == "bottom"
    assert [item["id"] for item in json.loads(app_module.public_regional_ad(request).body)["ads"]] == ["first-ad", "second-ad"]
    # Editing an ad through the existing endpoint does not clear its list visibility.
    edited = app_module.admin_update_regional_ads(request, {"ads": [dict(item, hidden_from_list=False) for item in saved["ads"]]})
    assert all(item["hidden_from_list"] for item in edited["ads"])
    stopped = app_module.admin_regional_ad_action(change(action="stop", ad_ids=["first-ad"]), request)
    assert stopped["ads"][0]["hidden_from_list"] and not stopped["ads"][0]["enabled"]
    restored = app_module.admin_regional_ad_action(change(action="restore", ad_ids=["first-ad"]), request)
    assert not restored["ads"][0]["hidden_from_list"] and not restored["ads"][0]["enabled"]
    assert restored["ads"][1]["hidden_from_list"]
    persisted = load_room_settings(app_module.ROOM_SETTINGS_PATH)[app_module.LOBBY_SETTINGS_STORAGE_KEY]
    assert persisted["regional_ads"] == restored["ads"]


def test_public_metric_endpoint_records_active_ad_and_admin_returns_totals(tmp_path, monkeypatch) -> None:
    store = AnalyticsStore(tmp_path / "analytics.sqlite3")
    now = datetime.now(timezone.utc)
    period = {
        "starts_at": (now - timedelta(days=1)).isoformat(),
        "ends_at": (now + timedelta(days=1)).isoformat(),
    }
    monkeypatch.setattr(
        app_module,
        "REGIONAL_AD_SETTINGS",
        normalize_ads([ad("kanto-ad", ["関東"], surfaces=["public_room", "score_attack"], **period)]),
    )
    monkeypatch.setattr(app_module, "ANALYTICS_STORE", store)
    monkeypatch.setattr(app_module, "_require_site_admin", lambda _request: None)
    request = Request({
        "type": "http",
        "method": "POST",
        "path": "/api/regional-ad/metric",
        "headers": [(b"cf-ipcountry", b"JP"), (b"cf-region-code", b"JP-13")],
        "query_string": b"",
    })

    assert app_module.record_regional_ad_metric(
        app_module.RegionalAdMetricRequest(
            ad_id="kanto-ad",
            event="impression",
            surface="score_attack",
            viewer_measurement=True,
            viewer_first=True,
            surface_viewer_first=True,
        ),
        request,
    ) == {"ok": True}
    assert app_module.record_regional_ad_metric(
        app_module.RegionalAdMetricRequest(ad_id="kanto-ad", event="click", surface="score_attack"),
        request,
    ) == {"ok": True}
    payload = app_module.admin_regional_ads(request)
    assert payload["metrics_recent_days"] == 30
    assert payload["metrics"]["kanto-ad"]["impressions"] == 1
    assert payload["metrics"]["kanto-ad"]["clicks"] == 1
    assert payload["metrics"]["kanto-ad"]["viewers"] == 1
    assert payload["metrics"]["kanto-ad"]["measured_impressions"] == 1
    assert payload["metrics"]["kanto-ad"]["impressions_per_viewer"] == 1.0
    assert payload["metrics"]["kanto-ad"]["click_rate"] == 100.0
    assert payload["metrics"]["kanto-ad"]["surfaces"] == [{
        "surface": "score_attack",
        "impressions": 1,
        "clicks": 1,
        "viewers": 1,
        "measured_impressions": 1,
        "click_rate": 100.0,
        "impressions_per_viewer": 1.0,
    }]

    with pytest.raises(HTTPException) as error:
        app_module.record_regional_ad_metric(
            app_module.RegionalAdMetricRequest(ad_id="another-ad", event="click"),
            request,
        )
    assert error.value.status_code == 400


def test_metric_endpoint_accepts_every_ad_in_current_carousel(tmp_path, monkeypatch) -> None:
    now = datetime.now(timezone.utc)
    period = {
        "starts_at": (now - timedelta(days=1)).isoformat(),
        "ends_at": (now + timedelta(days=1)).isoformat(),
    }
    monkeypatch.setattr(
        app_module,
        "REGIONAL_AD_SETTINGS",
        normalize_ads([
            ad("kanto-01", ["関東"], **period),
            ad("kanto-02", ["関東"], **period),
            ad("kanto-03", ["関東"], **period),
        ]),
    )
    monkeypatch.setattr(app_module, "ANALYTICS_STORE", AnalyticsStore(tmp_path / "analytics.sqlite3"))
    request = Request({
        "type": "http",
        "method": "POST",
        "path": "/api/regional-ad/metric",
        "headers": [(b"cf-ipcountry", b"JP"), (b"cf-region-code", b"JP-13")],
        "query_string": b"",
    })
    assert app_module.record_regional_ad_metric(
        app_module.RegionalAdMetricRequest(ad_id="kanto-03", event="impression"),
        request,
    ) == {"ok": True}


def test_regional_ad_frontend_reports_and_admin_displays_metrics() -> None:
    script = (ROOT / "frontend" / "regionalAds.js").read_text(encoding="utf-8")
    admin = (ROOT / "frontend" / "admin.html").read_text(encoding="utf-8")
    index = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'recordMetric(ad.id, "impression", currentSurface, false' in script
    assert "const DAILY_LIMIT = 3" in script
    assert "const AUTO_SLIDE_MS = 60 * 1000" in script
    assert "showIndex(currentIndex + 1, false)" in script
    assert "carouselAds = ads;" in script
    assert "shownInContext.has(ad.id)" in script
    assert "viewer_first: exposure.viewerFirst" in script
    assert "viewer_measurement: true" in script
    assert "surface_viewer_first: exposure.surfaceViewerFirst" in script
    assert 'recordMetric(link.dataset.adId, "click", currentSurface, true)' in script
    assert '"/api/regional-ad/metric"' in script
    assert "日別・表示場所別・地方別の実績" in admin
    assert 'value="score_attack"' in admin
    assert "クリック率" in admin
    assert "閲覧ブラウザー" in (ROOT / "frontend" / "admin-ad-report.js").read_text(encoding="utf-8")
    assert "regionalAdMetrics" in admin
    assert ".regional-ad strong { display:block; font-size:12px; }" in index
    assert ".regional-ad p { margin:4px 0 0; font-size:13px;" in index
    assert 'openMark.className = "regional-ad-open"' in script
    assert 'id="regionalAdTrack"' in index
    assert 'id="regionalAdDots"' in index
    assert 'id="regionalAdTopAnchor"' in index
    assert 'id="regionalAdBottomAnchor"' in index
    assert 'id="regionalAdPosition"' in admin
    assert 'id="regionalAdPositionSave"' in admin
    assert 'id="regionalAdCarouselSets"' not in admin
    assert all(f'id="regionalAd{control}"' in admin for control in ("TargetMode", "Priority", "NoEnd", "ShowHidden", "VisibilityAction"))
    assert 'id="regionalAdBackgroundTheme"' in admin
    assert 'background_theme:regionalAdField("BackgroundTheme").value' in admin
    assert "applyPosition(data.position)" in script
    assert "slide.dataset.theme" in script
    assert '.regional-ad-slide[data-theme="blue"]' in index
    assert 'state.trace_attempt_id || "active"' in index
    assert '"score_attack"' in index


def test_admin_save_failure_restores_previous_ads(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "REGIONAL_AD_SETTINGS", normalize_ads([ad("first-ad", [])]))
    monkeypatch.setattr(app_module, "REGIONAL_AD_POSITION", "top")
    monkeypatch.setattr(app_module, "ROOM_SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(app_module, "_require_site_admin", lambda _request: None)
    monkeypatch.setattr(app_module, "_save_persisted_room_management_settings", lambda: False)
    with pytest.raises(HTTPException) as error:
        app_module.admin_update_regional_ads(None, {
            "ads": [ad("second-ad", [])],
            "position": "bottom",
        })
    assert error.value.status_code == 500
    assert app_module.REGIONAL_AD_SETTINGS[0]["id"] == "first-ad"
    assert app_module.REGIONAL_AD_POSITION == "top"


def test_invalid_regional_ad_position_is_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "REGIONAL_AD_SETTINGS", [])
    monkeypatch.setattr(app_module, "REGIONAL_AD_POSITION", "top")
    monkeypatch.setattr(app_module, "ROOM_SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(app_module, "_require_site_admin", lambda _request: None)
    with pytest.raises(HTTPException) as error:
        app_module.admin_update_regional_ads(None, {"ads": [], "position": "center"})
    assert error.value.status_code == 400
    assert app_module.REGIONAL_AD_POSITION == "top"
