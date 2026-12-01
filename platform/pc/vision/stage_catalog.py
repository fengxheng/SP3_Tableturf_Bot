"""Canonical Splatoon 3 Tableturf stage & NPC catalog + DECK_SELECT minimap recognizer.

Reads `platform/pc/configs/tableturf_official_db.json` once (cached) to provide:
  - Name/alias lookup across code_name, Chinese name, English name, and snake_case config names
  - D4-invariant wall_mask / MapConfig -> canonical StageInfo identification
  - Official NPC name (with template alias normalization) -> StageInfo resolution
  - Fast (~1 ms) DECK_SELECT bottom-left minimap stage recognition
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vision.config import MapConfig

DEFAULT_OFFICIAL_DB_PATH: Path = (
    Path(__file__).resolve().parent.parent / "configs" / "tableturf_official_db.json"
)

# Known typo / alias differences between visual template files and official CNzh DB
_DEFAULT_NPC_ALIASES: Dict[str, str] = {
    "竹英雄": "竹荚雄",
}

# In-game Tableturf Dojo Simplified Chinese names that differ from tableturf_official_db.json
# (e.g. 'Mother' appears as '员工' in the Dojo & RESULT_SCORE banner, not '阿母').
_NPC_IN_GAME_DISPLAY_OVERRIDES: Dict[str, str] = {
    "Mother": "员工",
}

# Extra lookup aliases resolved onto canonical OfficialNpcInfo without breaking normalize_npc_name('阿母').
_NPC_EXTRA_LOOKUP_TO_CODE: Dict[str, str] = {
    "员工": "Mother",
}


def _norm_token(text: str) -> str:
    """Normalize stage/NPC identifiers by stripping punctuation/spaces/underscores and lowercasing."""
    return re.sub(r"[\s_\-'’`.]+", "", text.strip().lower())


def _ensure_1080(frame: np.ndarray) -> np.ndarray:
    fh, fw = frame.shape[:2]
    if fw == 1920 and fh == 1080:
        return frame
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)


@dataclass(frozen=True)
class StageInfo:
    """Canonical Tableturf stage geometry & metadata from the official DB."""

    code_name: str
    name_zh: str
    name_en: str
    rows: int
    cols: int
    playable_cells: int
    playable_mask: np.ndarray   # (rows, cols) bool
    spawn_a_mask: np.ndarray    # (rows, cols) bool ('A' or 'a')
    spawn_b_mask: np.ndarray    # (rows, cols) bool ('B' or 'b')
    prepainted_count: int = 0

    @property
    def display_name(self) -> str:
        if self.name_zh:
            return f"{self.name_zh} ({self.code_name})"
        return self.code_name


@dataclass(frozen=True)
class OfficialNpcInfo:
    """Official NPC metadata linking localized names to their Dojo stage."""

    order: int
    code_name: str
    name_zh: str
    name_en: str
    maps: Tuple[str, ...]


class StageCatalog:
    """Lookup & visual identification helper over the 15 official stages and 30 NPCs."""

    def __init__(
        self,
        stages: Optional[List[StageInfo]] = None,
        npcs: Optional[List[OfficialNpcInfo]] = None,
        npc_aliases: Optional[Dict[str, str]] = None,
    ) -> None:
        self._stages: Tuple[StageInfo, ...] = tuple(stages or ())
        self._npcs: Tuple[OfficialNpcInfo, ...] = tuple(npcs or ())
        self._npc_aliases: Dict[str, str] = dict(_DEFAULT_NPC_ALIASES)
        if npc_aliases:
            self._npc_aliases.update(npc_aliases)

        self._stage_by_exact: Dict[str, StageInfo] = {}
        self._stage_by_norm: Dict[str, StageInfo] = {}
        self._cfg_stage_cache: Dict[str, str] = {}
        self._stage_d4: Dict[str, Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], ...]] = {}
        for st in self._stages:
            for key in (st.code_name, st.name_zh, st.name_en):
                k = key.strip()
                if not k:
                    continue
                self._stage_by_exact[k.lower()] = st
                self._stage_by_norm[_norm_token(k)] = st

            variants: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            seen_bytes: set[bytes] = set()
            mp_u8 = st.playable_mask.astype(np.uint8)
            ma_u8 = st.spawn_a_mask.astype(np.uint8)
            mb_u8 = st.spawn_b_mask.astype(np.uint8)
            for rot_k in range(4):
                rp = np.rot90(mp_u8, rot_k)
                ra = np.rot90(ma_u8, rot_k)
                rb = np.rot90(mb_u8, rot_k)
                for flip in (False, True):
                    vp = np.fliplr(rp) if flip else rp
                    va = np.fliplr(ra) if flip else ra
                    vb = np.fliplr(rb) if flip else rb
                    sig = (
                        vp.shape[0].to_bytes(2, "little")
                        + vp.shape[1].to_bytes(2, "little")
                        + vp.tobytes()
                        + va.tobytes()
                        + vb.tobytes()
                    )
                    if sig not in seen_bytes:
                        seen_bytes.add(sig)
                        variants.append((vp, va, vb))
            self._stage_d4[st.code_name] = tuple(variants)

        self._npc_by_norm: Dict[str, OfficialNpcInfo] = {}
        self._npc_by_code: Dict[str, OfficialNpcInfo] = {}
        self._npc_index_by_code: Dict[str, int] = {}
        stage_npc_buckets: Dict[str, List[OfficialNpcInfo]] = {}
        for idx, npc in enumerate(self._npcs, start=1):
            code_key = npc.code_name.strip()
            if code_key:
                self._npc_by_code[code_key] = npc
                self._npc_index_by_code[code_key] = idx
            for key in (npc.name_zh, npc.name_en, npc.code_name):
                if key.strip():
                    self._npc_by_norm[_norm_token(key)] = npc
            for map_code in dict.fromkeys(m.strip() for m in npc.maps if m.strip()):
                stage_npc_buckets.setdefault(map_code, []).append(npc)

        self._npcs_by_stage: Dict[str, Tuple[OfficialNpcInfo, ...]] = {
            k: tuple(v) for k, v in stage_npc_buckets.items()
        }
        for alias, code_name in _NPC_EXTRA_LOOKUP_TO_CODE.items():
            npc_hit = self._npc_by_code.get(code_name)
            if npc_hit is not None:
                self._npc_by_norm[_norm_token(alias)] = npc_hit

    @classmethod
    def load(cls, db_path: str | Path = DEFAULT_OFFICIAL_DB_PATH) -> "StageCatalog":
        p = Path(db_path)
        if not p.is_file():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))

        stages: List[StageInfo] = []
        for s in raw.get("stages", []):
            lay = s.get("layout", [])
            if not lay:
                continue
            play = np.array([[ch != "#" for ch in row] for row in lay], dtype=bool)
            sp_a = np.array([[ch in ("A", "a") for ch in row] for row in lay], dtype=bool)
            sp_b = np.array([[ch in ("B", "b") for ch in row] for row in lay], dtype=bool)
            pre = sum(1 for row in lay for ch in row if ch in ("a", "b"))
            stages.append(
                StageInfo(
                    code_name=str(s["code_name"]),
                    name_zh=str(s.get("name_zh", "")),
                    name_en=str(s.get("name_en", "")),
                    rows=int(s.get("rows", play.shape[0])),
                    cols=int(s.get("cols", play.shape[1])),
                    playable_cells=int(s.get("playable_cells", int(play.sum()))),
                    playable_mask=play,
                    spawn_a_mask=sp_a,
                    spawn_b_mask=sp_b,
                    prepainted_count=pre,
                )
            )

        npcs: List[OfficialNpcInfo] = []
        for n in raw.get("npcs", []):
            npcs.append(
                OfficialNpcInfo(
                    order=int(n.get("order", 0)),
                    code_name=str(n.get("code_name", "")),
                    name_zh=str(n.get("name_zh", "")),
                    name_en=str(n.get("name_en", "")),
                    maps=tuple(str(m) for m in n.get("maps", [])),
                )
            )
        return cls(stages=stages, npcs=npcs)

    @property
    def stages(self) -> Tuple[StageInfo, ...]:
        return self._stages

    @property
    def npcs(self) -> Tuple[OfficialNpcInfo, ...]:
        return self._npcs

    def resolve_stage_name(self, query: str) -> Optional[StageInfo]:
        """Resolve code_name, Chinese name, English name, or snake_case variant to StageInfo."""
        q = query.strip()
        if not q:
            return None
        hit = self._stage_by_exact.get(q.lower())
        if hit is not None:
            return hit
        hit = self._stage_by_norm.get(_norm_token(q))
        if hit is not None:
            return hit
        return None

    def format_stage_label(self, code_or_raw: str) -> str:
        """Format a map code or raw name into '中文名 (CodeName)', or fallback cleanly."""
        raw = code_or_raw.strip()
        if not raw:
            return "未知地图"
        st = self.resolve_stage_name(raw)
        return st.display_name if st is not None else raw

    def identify_wall_mask(
        self, wall_mask: np.ndarray, min_iou: float = 0.95
    ) -> Optional[StageInfo]:
        """Identify a canonical StageInfo from a 27x27 boolean wall_mask (D4-invariant)."""
        if not self._stages:
            return None
        play = ~(np.asarray(wall_mask, dtype=bool))
        if not np.any(play):
            return None
        rs, cs = np.nonzero(play)
        crop = play[int(rs.min()) : int(rs.max()) + 1, int(cs.min()) : int(cs.max()) + 1]

        best_stage: Optional[StageInfo] = None
        best_iou = 0.0
        for st in self._stages:
            for vp_u8, _, _ in self._stage_d4.get(st.code_name, ()):
                if vp_u8.shape != crop.shape:
                    continue
                vp = vp_u8 > 0
                union = int(np.count_nonzero(vp | crop))
                if union == 0:
                    continue
                iou = int(np.count_nonzero(vp & crop)) / float(union)
                if iou > best_iou:
                    best_iou = iou
                    best_stage = st
        if best_stage is not None and best_iou >= min_iou:
            return best_stage
        return None

    def identify_map_config(self, cfg: MapConfig) -> Optional[StageInfo]:
        """Identify canonical StageInfo for a MapConfig via wall_mask first, then map_name."""
        try:
            hit = self.identify_wall_mask(cfg.wall_mask_array())
            if hit is not None:
                return hit
        except Exception:
            pass
        return self.resolve_stage_name(cfg.map_name)

    def find_map_config(
        self, stage_code: str, configs: Sequence[MapConfig]
    ) -> Optional[MapConfig]:
        """Return the first MapConfig in configs whose identified stage equals stage_code."""
        target = self.resolve_stage_name(stage_code) if stage_code.strip() else None
        if target is None:
            return None
        for cfg in configs:
            key = cfg.map_name
            if key not in self._cfg_stage_cache:
                st = self.identify_map_config(cfg)
                self._cfg_stage_cache[key] = st.code_name if st is not None else ""
            if self._cfg_stage_cache[key] == target.code_name:
                return cfg
        return None

    def normalize_npc_name(self, npc_name: str) -> str:
        """Trim whitespace and normalize known NPC template aliases."""
        cleaned = npc_name.strip()
        if not cleaned:
            return ""
        return self._npc_aliases.get(cleaned, cleaned)

    def resolve_npc_stage(
        self, npc_name: str, npc_level: int = 0
    ) -> Optional[StageInfo]:
        """Resolve an opponent NPC name (+ optional level 1..3) to their Dojo StageInfo."""
        norm_name = self.normalize_npc_name(npc_name)
        if not norm_name:
            return None
        npc = self._npc_by_norm.get(_norm_token(norm_name))
        if npc is None or not npc.maps:
            return None
        idx = (int(npc_level) - 1) if npc_level in (1, 2, 3) else (len(npc.maps) - 1)
        idx = max(0, min(len(npc.maps) - 1, idx))
        return self.resolve_stage_name(npc.maps[idx])

    def npc_display_name(self, npc: OfficialNpcInfo) -> str:
        """Return the opponent's Simplified Chinese in-game Tableturf display name."""
        return _NPC_IN_GAME_DISPLAY_OVERRIDES.get(npc.code_name, npc.name_zh)

    def npc_by_catalog_index(self, index: int) -> Optional[OfficialNpcInfo]:
        """Return the OfficialNpcInfo at 1-based official catalog index (1..30), or None."""
        idx = int(index)
        if 1 <= idx <= len(self._npcs):
            return self._npcs[idx - 1]
        return None

    def npc_catalog_index(self, query: str) -> Optional[int]:
        """Return the 1-based official catalog index (1..30) for an NPC name/alias/query."""
        raw = query.strip()
        if not raw:
            return None
        norm_raw = self.normalize_npc_name(raw)
        for cand in (norm_raw, raw):
            hit = self._npc_by_norm.get(_norm_token(cand))
            if hit is not None:
                return self._npc_index_by_code.get(hit.code_name.strip())
        resolved = self.resolve_npc_query(raw)
        if resolved:
            hit = self._npc_by_norm.get(_norm_token(resolved))
            if hit is not None:
                return self._npc_index_by_code.get(hit.code_name.strip())
        return None

    def npc_aliases(self, npc: OfficialNpcInfo) -> Tuple[str, ...]:
        """Return known aliases (legacy template typos, raw DB names, English name) for an NPC."""
        disp = self.npc_display_name(npc)
        aliases: List[str] = []
        seen: set[str] = {disp}

        def _add(val: str) -> None:
            cleaned = val.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                aliases.append(cleaned)

        for src_alias, target_name in self._npc_aliases.items():
            if target_name == disp or target_name == npc.name_zh:
                _add(src_alias)
        _add(npc.name_zh)
        _add(npc.name_en)
        return tuple(aliases)

    def resolve_npc_query(self, query: str) -> Optional[str]:
        """Resolve an exact, alias, English, code-name, or unique substring query to display name."""
        raw = query.strip()
        if not raw:
            return None

        norm_raw = self.normalize_npc_name(raw)
        for cand in (norm_raw, raw):
            hit = self._npc_by_norm.get(_norm_token(cand))
            if hit is not None:
                return self.npc_display_name(hit)

        q_low = raw.lower()
        q_norm_low = norm_raw.lower()
        matches: List[str] = []
        seen_codes: set[str] = set()
        for npc in self._npcs:
            disp = self.npc_display_name(npc)
            fields = (disp, npc.name_zh, npc.name_en, npc.code_name, *self.npc_aliases(npc))
            if any(
                (q_low in f.lower() or (q_norm_low and q_norm_low in f.lower()))
                for f in fields
                if f
            ):
                if npc.code_name not in seen_codes:
                    seen_codes.add(npc.code_name)
                    matches.append(disp)
        if len(matches) == 1:
            return matches[0]
        return None

    def official_npc_catalog(self) -> List[Dict[str, Any]]:
        """Return all official NPCs in Order sequence with 1-based indices and stage metadata."""
        out: List[Dict[str, Any]] = []
        for idx, npc in enumerate(self._npcs, start=1):
            st = (
                self.resolve_stage_name(npc.maps[-1])
                if npc.maps
                else None
            )
            out.append(
                {
                    "index": idx,
                    "order": int(npc.order),
                    "code_name": npc.code_name,
                    "name": self.npc_display_name(npc),
                    "name_zh": npc.name_zh,
                    "name_en": npc.name_en,
                    "aliases": list(self.npc_aliases(npc)),
                    "stage_code": st.code_name if st is not None else "",
                    "stage_name_zh": st.name_zh if st is not None else "",
                }
            )
        return out

    def stage_npc_names(self, map_code_or_name: str) -> List[str]:
        """Return ordered unique in-game display names for all official NPCs on a stage."""
        st = self.resolve_stage_name(map_code_or_name)
        if st is None:
            return []
        out: List[str] = []
        seen: set[str] = set()
        for npc in self._npcs_by_stage.get(st.code_name, ()):
            disp = self.npc_display_name(npc)
            if disp and disp not in seen:
                seen.add(disp)
                out.append(disp)
        return out

    def all_npc_display_names(self) -> List[str]:
        """Return all 30 official Dojo NPC in-game Simplified Chinese display names."""
        out: List[str] = []
        for npc in self._npcs:
            disp = self.npc_display_name(npc)
            if disp:
                out.append(disp)
        return out

    def unique_npc_for_stage(self, map_code_or_name: str) -> Optional[str]:
        """If exactly one official NPC plays on this stage, return their in-game display name."""
        st = self.resolve_stage_name(map_code_or_name)
        if st is None:
            return None
        matches = self._npcs_by_stage.get(st.code_name, ())
        if len(matches) == 1:
            disp = self.npc_display_name(matches[0])
            if disp:
                return disp
        return None

    def identify_deck_select_minimap(
        self,
        frame_bgr: np.ndarray,
        min_score: float = 0.72,
        min_margin: float = 0.05,
    ) -> Tuple[Optional[StageInfo], float]:
        """Recognize the active stage from the bottom-left DECK_SELECT minimap preview."""
        if not self._stages or frame_bgr is None or frame_bgr.size == 0:
            return None, 0.0

        f1080 = _ensure_1080(frame_bgr)
        x0_r, y0_r, x1_r, y1_r = 52, 750, 256, 1030
        roi = f1080[y0_r:y1_r, x0_r:x1_r]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Exclude top-left yellow checkmark above minimap
        is_check = (
            (hsv[:, :, 0] >= 20)
            & (hsv[:, :, 0] <= 52)
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 140)
        )
        check_zone = np.zeros(roi.shape[:2], dtype=bool)
        check_zone[:55, :65] = True

        is_neutral = (hsv[:, :, 1] < 65) | (hsv[:, :, 2] < 48)
        is_cyan = (
            (hsv[:, :, 0] >= 75)
            & (hsv[:, :, 0] <= 122)
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 90)
        )
        is_orange = (
            (hsv[:, :, 0] >= 5)
            & (hsv[:, :, 0] <= 48)
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 90)
        )
        fg = (is_neutral | is_cyan | is_orange) & ~(is_check & check_zone)

        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
            fg.astype(np.uint8), connectivity=8
        )
        clean = np.zeros_like(fg)
        for k in range(1, n_lbl):
            if int(stats[k, cv2.CC_STAT_AREA]) >= 400:
                clean[labels == k] = True

        if not np.any(clean) or float(clean.mean()) > 0.96:
            return None, 0.0

        ys, xs = np.nonzero(clean)
        by0, by1 = int(ys.min()), int(ys.max())
        bx0, bx1 = int(xs.min()), int(xs.max())
        pad = 3
        if (by1 + 1 - by0) <= (2 * pad + 20) or (bx1 + 1 - bx0) <= (2 * pad + 20):
            return None, 0.0

        crop_mask = clean[by0 + pad : by1 + 1 - pad, bx0 + pad : bx1 + 1 - pad]
        crop_hsv = hsv[by0 + pad : by1 + 1 - pad, bx0 + pad : bx1 + 1 - pad]
        crop_gray = cv2.cvtColor(
            roi[by0 + pad : by1 + 1 - pad, bx0 + pad : bx1 + 1 - pad],
            cv2.COLOR_BGR2GRAY,
        ).astype(np.float32)
        bh, bw = crop_mask.shape

        cyan_mask = (
            (crop_hsv[:, :, 0] >= 75)
            & (crop_hsv[:, :, 0] <= 122)
            & (crop_hsv[:, :, 1] >= 90)
            & (crop_hsv[:, :, 2] >= 90)
        )
        oran_mask = (
            (crop_hsv[:, :, 0] >= 5)
            & (crop_hsv[:, :, 0] <= 48)
            & (crop_hsv[:, :, 1] >= 90)
            & (crop_hsv[:, :, 2] >= 90)
        )
        obs_sp = cyan_mask | oran_mask
        obs_sp_cnt = int(np.count_nonzero(obs_sp))
        obs_sp_frac = float(obs_sp_cnt) / float(max(1, bh * bw))
        obs_wall = ~crop_mask
        obs_wall_cnt = int(np.count_nonzero(obs_wall))
        inner_hole_frac = (
            float(np.mean(obs_wall[3:-3, 3:-3])) if (bh > 10 and bw > 10) else 0.0
        )
        ar_obs = bh / max(1.0, float(bw))

        raw_cands: List[Tuple[StageInfo, float, float, float]] = []
        for st in self._stages:
            best_key = -1e9
            best_tuple: Optional[Tuple[float, float, float]] = None
            for mp_u8, ma_u8, mb_u8 in self._stage_d4.get(st.code_name, ()):
                r_eff, c_eff = mp_u8.shape
                ar_exp = r_eff / float(c_eff)
                ar_sim = min(ar_obs, ar_exp) / max(ar_obs, ar_exp)

                rz = cv2.resize(mp_u8, (bw, bh), interpolation=cv2.INTER_NEAREST) > 0
                union = int(np.count_nonzero(rz | crop_mask))
                if union == 0:
                    continue
                iou = int(np.count_nonzero(rz & crop_mask)) / float(union)

                # Explicit interior wall/hole consistency (strongly separates CenterHole vs Square)
                exp_wall = ~rz
                exp_wall_cnt = int(np.count_nonzero(exp_wall))
                if exp_wall_cnt >= int(0.01 * bh * bw):
                    obs_wall_in_exp = int(np.count_nonzero(obs_wall & exp_wall))
                    wall_recall = min(1.0, (obs_wall_in_exp / float(exp_wall_cnt)) / 0.45)
                    wall_prec = (
                        (obs_wall_in_exp / float(obs_wall_cnt))
                        if obs_wall_cnt > int(0.015 * bh * bw)
                        else 1.0
                    )
                    hole_score = 0.6 * wall_recall + 0.4 * wall_prec
                else:
                    hole_score = (
                        1.0
                        if inner_hole_frac < 0.01
                        else max(0.0, 1.0 - inner_hole_frac / 0.035)
                    )

                rz_a = cv2.resize(ma_u8, (bw, bh), interpolation=cv2.INTER_NEAREST) > 0
                rz_b = cv2.resize(mb_u8, (bw, bh), interpolation=cv2.INTER_NEAREST) > 0
                exp_sp_frac = (int(ma_u8.sum()) + int(mb_u8.sum())) / float(r_eff * c_eff)
                sp_ratio = min(exp_sp_frac + 0.004, obs_sp_frac + 0.004) / max(
                    exp_sp_frac + 0.004, obs_sp_frac + 0.004
                )

                if obs_sp_cnt > 10:
                    k_sz = max(3, int(round(min(bw / c_eff, bh / r_eff) * 1.25)))
                    ker = np.ones((k_sz, k_sz), dtype=np.uint8)
                    da = cv2.dilate(rz_a.astype(np.uint8), ker) > 0
                    db_m = cv2.dilate(rz_b.astype(np.uint8), ker) > 0
                    sp_hit = float(
                        np.count_nonzero((oran_mask & da) | (cyan_mask & db_m))
                    ) / float(obs_sp_cnt)
                else:
                    sp_hit = 0.5

                # Masked interior gridline contrast + per-gridline positivity rate
                yc = np.clip(
                    np.rint((np.arange(r_eff) + 0.5) * (bh / r_eff)).astype(int), 0, bh - 1
                )
                xc = np.clip(
                    np.rint((np.arange(c_eff) + 0.5) * (bw / c_eff)).astype(int), 0, bw - 1
                )
                yg = np.clip(
                    np.rint(np.arange(1, r_eff) * (bh / r_eff)).astype(int), 0, bh - 1
                )
                xg = np.clip(
                    np.rint(np.arange(1, c_eff) * (bw / c_eff)).astype(int), 0, bw - 1
                )

                row_c_means = [
                    float(crop_gray[y, rz[y, :]].mean()) for y in yc if rz[y, :].any()
                ]
                row_g_means = [
                    float(crop_gray[y, rz[y, :]].mean()) for y in yg if rz[y, :].any()
                ]
                col_c_means = [
                    float(crop_gray[rz[:, x], x].mean()) for x in xc if rz[:, x].any()
                ]
                col_g_means = [
                    float(crop_gray[rz[:, x], x].mean()) for x in xg if rz[:, x].any()
                ]

                gc_list: List[float] = []
                hit_list: List[float] = []
                if row_c_means and row_g_means:
                    c_med = float(np.median(row_c_means))
                    gc_list.append(float(np.mean(row_g_means)) - c_med)
                    hit_list.extend(1.0 if g > c_med + 2.0 else 0.0 for g in row_g_means)
                if col_c_means and col_g_means:
                    c_med = float(np.median(col_c_means))
                    gc_list.append(float(np.mean(col_g_means)) - c_med)
                    hit_list.extend(1.0 if g > c_med + 2.0 else 0.0 for g in col_g_means)
                gc = float(np.mean(gc_list)) if gc_list else 0.0
                ghit = float(np.mean(hit_list)) if hit_list else 0.0

                base = (
                    0.30 * iou
                    + 0.22 * ar_sim
                    + 0.14 * sp_hit
                    + 0.08 * sp_ratio
                    + 0.12 * hole_score
                )
                sel_key = base + 0.005 * gc + 0.07 * ghit
                if sel_key > best_key:
                    best_key = sel_key
                    best_tuple = (base, gc, ghit)
            if best_tuple is not None:
                raw_cands.append((st, *best_tuple))

        if not raw_cands:
            return None, 0.0

        max_gc = max(12.0, max(gc for _, _, gc, _ in raw_cands))
        scored: List[Tuple[float, StageInfo]] = []
        for st, base, gc, ghit in raw_cands:
            grid_score = 0.5 * float(np.clip(gc / max_gc, 0.0, 1.0)) + 0.5 * ghit
            scored.append((base + 0.14 * grid_score, st))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_stage = scored[0]
        second_score = scored[1][0] if len(scored) >= 2 else 0.0
        if best_score >= min_score and (
            len(scored) == 1 or (best_score - second_score) >= min_margin
        ):
            return best_stage, float(best_score)
        return None, float(best_score)


@functools.lru_cache(maxsize=1)
def get_default_stage_catalog() -> StageCatalog:
    """Load and cache the default official stage & NPC catalog."""
    return StageCatalog.load(DEFAULT_OFFICIAL_DB_PATH)
