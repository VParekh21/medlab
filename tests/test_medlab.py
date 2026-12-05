import numpy as np
from PIL import Image, ImageDraw

from projects.cry import model as cry
from projects.pills import search as pills
from projects.surgery import simulate as surg
from projects.trials import api, match
from projects.tug import analyze as tug


def test_criteria_split_and_ages():
    inc, exc = api.split_criteria("Inclusion Criteria:\n\n* Adults with T2D\n* HbA1c 7-10%\n\nExclusion Criteria:\n\n* Pregnancy\n* eGFR \\<30")
    assert inc == ["Adults with T2D", "HbA1c 7-10%"] and exc == ["Pregnancy", "eGFR <30"]
    assert api._age_years("18 Years") == 18 and abs(api._age_years("6 Months") - 0.5) < 1e-9 and api._age_years(None) is None


def test_hard_checks():
    t = {"min_age": 18.0, "max_age": 65.0, "min_age_txt": "18 Years", "max_age_txt": "65 Years", "sex": "FEMALE", "countries": ["India"]}
    ok = match.hard_checks(match.Patient("asthma", 40, "female", "India"), t)
    bad = match.hard_checks(match.Patient("asthma", 70, "male", "Brazil"), t)
    assert [c["status"] for c in ok] == ["meets", "meets", "meets"]
    assert [c["status"] for c in bad] == ["fails", "fails", "unknown"]


def test_tug_timing_on_known_tracks():
    for true_s, risky in ((9.0, False), (14.0, True)):
        L, t = tug.synthetic(true_s)
        r = tug.analyze(L, t, 15)
        assert r["valid"] and abs(r["tug_s"] - true_s) < 0.6
        assert (r["tug_s"] >= tug.CDC_CUTOFF) == risky
        assert len(r["turns_at"]) >= 1


def test_tug_rejects_no_sit_stand():
    L, t = tug.synthetic(10)
    L[:, :, :2] = L[60:61, :, :2]  # frozen standing pose
    assert not tug.analyze(L, t, 15)["valid"]


def test_cry_windows_shape():
    y = np.random.default_rng(0).normal(0, .1, int(cry.SR * 5.5)).astype(np.float32)
    w = cry.windows(y)
    assert w.shape[0] == 4 and w.shape[1:3] == (1, cry.N_MELS)
    assert cry.windows(y[: cry.SR // 2]).shape[0] == 1  # short clips are looped, not dropped


def test_pill_crop_finds_the_pill():
    im = Image.new("RGB", (400, 300), (235, 235, 235))
    ImageDraw.Draw(im).ellipse((250, 180, 310, 220), fill=(200, 60, 60))
    c = pills.crop(im)
    assert c.width < 150 and c.height < 150


def test_surgery_sim_has_all_phases_in_order():
    f, y = surg.video(3)
    assert f.shape[1:] == (surg.SIZE, surg.SIZE, 3)
    assert list(np.unique(y)) == list(range(7)) and (np.diff(y) >= 0).all()
