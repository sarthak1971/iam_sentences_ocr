"""Document-mode preprocessing: clean a photo/scan and split it into text lines.

Steps: flatten background -> optionally wipe red annotations -> ink mask ->
find lines (autocorrelation pitch + smoothed projection valleys) -> per-line crops
(dark ink on white paper, 3-channel) ready for the CRNN.
"""
import cv2
import numpy as np

MAX_SIDE = 3000


def _flatten_background(gray):
    h, w = gray.shape
    s = 600.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else gray
    k = 15
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    if bg.shape != gray.shape:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, np.maximum(bg, 1), scale=255)


def clean_page(img, drop_red=True):
    """Return (clean_gray, ink_mask). clean_gray is dark ink on pure white."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    norm = _flatten_background(gray)
    if drop_red:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 80, 60), (10, 255, 255)) | cv2.inRange(hsv, (170, 80, 60), (180, 255, 255))
        norm[cv2.dilate(red, np.ones((7, 7), np.uint8)) > 0] = 255
    _, ink = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = np.where(stats[:, cv2.CC_STAT_AREA] < 12)[0]
    ink[np.isin(labels, small[small != 0])] = 0
    clean = norm.copy()
    clean[cv2.dilate(ink, np.ones((3, 3), np.uint8)) == 0] = 255   # wipe paper noise, keep stroke edges
    lo = float(np.percentile(clean[ink > 0], 5)) if (ink > 0).any() else 0.0
    clean = np.clip((clean.astype(np.float32) - lo) * 255.0 / max(255.0 - lo, 1.0), 0, 255).astype(np.uint8)
    return clean, ink


def _smooth(v, sigma):
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return np.convolve(v, k / k.sum(), mode="same")


def _word_height(ink):
    """Median height of word-sized blobs (letters merged horizontally): a scale for the text size."""
    k = max(9, ink.shape[1] // 40)
    blobs = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    hs = stats[1:, cv2.CC_STAT_HEIGHT][stats[1:, cv2.CC_STAT_AREA] > 30]
    return float(np.median(hs)) if len(hs) else 12.0


def _pitch(prof, ink):
    H = len(prof)
    if H < 40:
        return None
    p = prof - prof.mean()
    ac = np.correlate(p, p, "full")[H - 1:]
    ac = ac / (ac[0] + 1e-9)
    lo, hi = max(12, int(0.7 * _word_height(ink))), H // 2
    if hi <= lo + 2:
        return None
    lag = lo + int(np.argmax(ac[lo:hi]))
    return lag if ac[lag] > 0.12 else None


def find_bands(ink, n_lines=0):
    """Return (list of (y0, y1) line bands, pitch)."""
    prof = (ink > 0).sum(axis=1).astype(np.float32)
    rows = np.where(prof > 0)[0]
    if len(rows) == 0:
        return [], None
    top, bot = int(rows[0]), int(rows[-1]) + 1
    pitch = _pitch(prof, ink)
    if n_lines == 1 or pitch is None and not n_lines:
        return [(top, bot)], pitch
    pitch = pitch or max(12, (bot - top) // max(n_lines, 1))
    sm = _smooth(prof, max(2.0, pitch * 0.12))
    cand = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1] and sm[i] >= 0.2 * sm.max()]
    min_dist = pitch * (0.4 if n_lines else 0.6)
    peaks = []
    for i in sorted(cand, key=lambda i: -sm[i]):
        if all(abs(i - j) >= min_dist for j in peaks):
            peaks.append(i)
    if n_lines:
        peaks = peaks[:n_lines]
    peaks = sorted(peaks)
    if not peaks:
        return [(top, bot)], pitch
    cuts = [top]
    for a, b in zip(peaks[:-1], peaks[1:]):
        cuts.append(a + int(np.argmin(sm[a:b + 1])))
    cuts.append(bot)
    ov = int(pitch * 0.12)
    bands = [(max(0, cuts[i] - ov), min(len(prof), cuts[i + 1] + ov)) for i in range(len(peaks))]
    mass = [float(prof[a:b].sum()) for a, b in bands]
    med = float(np.median(mass))
    return [bd for bd, m in zip(bands, mass) if m >= 0.15 * med], pitch


def split_document(img, drop_red=True, n_lines=0, pad=0.08):
    """Return dict(lines=[{crop, box}], overlay, pitch). crop is 3-channel uint8."""
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    clean, ink = clean_page(img, drop_red)
    bands, pitch = find_bands(ink, n_lines)
    overlay = img.copy()
    lines = []
    for k, (y0, y1) in enumerate(bands):
        band_ink = ink[y0:y1]
        cols = np.where((band_ink > 0).any(axis=0))[0]
        if len(cols) == 0:
            continue
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        crop = clean[y0:y1, x0:x1]
        py, px = max(4, int((y1 - y0) * pad)), max(6, int((y1 - y0) * pad * 1.5))
        crop = cv2.copyMakeBorder(crop, py, py, px, px, cv2.BORDER_CONSTANT, value=255)
        lines.append({"crop": cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), "box": [x0, y0, x1, y1]})
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 160, 0), 2)
        cv2.putText(overlay, str(k + 1), (x0 + 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 160, 0), 2)
    return {"lines": lines, "overlay": overlay, "pitch": pitch}
