"""AI Gateway for missing-view synthesis with strict engine_locked enforcement."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import hashlib
from io import BytesIO
import math
from typing import Optional

import httpx
from PIL import Image, ImageDraw

from backend.config import Settings


class EngineLockedError(RuntimeError):
    """Raised whenever generative AI is invoked while engine_locked=True."""


class AIGateway(ABC):
    """Abstract multi-view synthesis gateway."""

    def _assert_unlocked(self, engine_locked: bool) -> None:
        if engine_locked:
            raise EngineLockedError(
                "Generative AI is strictly forbidden while engine_locked=True (CORE_3D_ENGINE)."
            )

    @abstractmethod
    async def generate_view(
        self,
        prompt: str,
        view_name: str,
        reference_images: Optional[list[bytes]] = None,
        seed: int = 0,
        engine_locked: bool = False,
    ) -> bytes:
        """Synthesize a single canonical view as PNG bytes."""


class MockAIGateway(AIGateway):
    """Offline CPU-friendly deterministic mock generator using Pillow.

    Produces clean 512x512 silhouettes on a uniform light background so both
    core3d_worker --mode validate (pHash/ORB) and --mode reconstruct (BG removal
    + Visual Hull + TSDF) succeed 100% offline.
    """

    _VIEW_STYLES: dict[str, dict[str, object]] = {
        "front": {"base": (64, 128, 210), "accent": (235, 195, 70), "pattern": "h_bars"},
        "right": {"base": (210, 92, 68), "accent": (70, 210, 170), "pattern": "v_bars"},
        "back": {"base": (78, 175, 112), "accent": (220, 110, 190), "pattern": "checker"},
        "left": {"base": (168, 92, 205), "accent": (240, 165, 60), "pattern": "diag_pos"},
        "top": {"base": (225, 152, 58), "accent": (65, 115, 200), "pattern": "rings"},
        "front_right": {"base": (72, 178, 196), "accent": (215, 85, 95), "pattern": "diag_neg"},
        "front_left": {"base": (196, 78, 145), "accent": (95, 205, 115), "pattern": "dots"},
        "bottom": {"base": (115, 125, 155), "accent": (235, 130, 75), "pattern": "cross"},
    }

    async def generate_view(
        self,
        prompt: str,
        view_name: str,
        reference_images: Optional[list[bytes]] = None,
        seed: int = 0,
        engine_locked: bool = False,
    ) -> bytes:
        self._assert_unlocked(engine_locked)

        size = 512
        img = Image.new("RGB", (size, size), (244, 246, 250))
        draw = ImageDraw.Draw(img)

        style = self._VIEW_STYLES.get(
            view_name,
            {"base": (120, 140, 170), "accent": (210, 160, 80), "pattern": "dots"},
        )
        h = hashlib.sha256(f"{prompt}|{view_name}|{seed}".encode("utf-8")).digest()

        def shift(rgb: tuple[int, int, int], offset: int) -> tuple[int, int, int]:
            return tuple(
                max(20, min(235, c + ((h[(offset + i) % len(h)] % 31) - 15)))
                for i, c in enumerate(rgb)
            )

        base_col = shift(style["base"], 0)  # type: ignore[arg-type]
        accent_col = shift(style["accent"], 4)  # type: ignore[arg-type]
        dark_col = tuple(max(15, c - 45) for c in base_col)

        # Centered canonical object silhouette (~64% of image) for solid Visual Hull overlap
        cx, cy = size // 2, size // 2
        if view_name == "top" or view_name == "bottom":
            rx, ry = 152, 152
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=base_col, outline=dark_col, width=4)
        else:
            rx, ry = 148, 160
            draw.rounded_rectangle(
                (cx - rx, cy - ry, cx + rx, cy + ry),
                radius=48,
                fill=base_col,
                outline=dark_col,
                width=4,
            )

        # Strong low-frequency shading blocks per view so 8x8 DCT pHash cleanly separates all views
        bright_col = tuple(min(240, c + 70) for c in base_col)
        very_dark = tuple(max(10, c - 80) for c in base_col)
        if view_name == "front":
            draw.rectangle((cx - 125, cy - 135, cx + 125, cy - 10), fill=very_dark)
            draw.rectangle((cx - 125, cy + 10, cx + 125, cy + 135), fill=bright_col)
        elif view_name == "right":
            draw.rectangle((cx - 125, cy - 135, cx - 10, cy + 135), fill=bright_col)
            draw.rectangle((cx + 10, cy - 135, cx + 125, cy + 135), fill=very_dark)
        elif view_name == "back":
            draw.rectangle((cx - 125, cy - 135, cx, cy), fill=very_dark)
            draw.rectangle((cx, cy, cx + 125, cy + 135), fill=very_dark)
            draw.rectangle((cx, cy - 135, cx + 125, cy), fill=bright_col)
            draw.rectangle((cx - 125, cy, cx, cy + 135), fill=bright_col)
        elif view_name == "left":
            draw.polygon([(cx - 125, cy - 135), (cx + 125, cy - 135), (cx - 125, cy + 135)], fill=very_dark)
            draw.polygon([(cx + 125, cy - 135), (cx + 125, cy + 135), (cx - 125, cy + 135)], fill=bright_col)
        elif view_name == "top":
            draw.ellipse((cx - 110, cy - 110, cx + 110, cy + 110), fill=very_dark)
            draw.ellipse((cx - 60, cy - 60, cx + 60, cy + 60), fill=bright_col)
        elif view_name == "front_right":
            draw.rectangle((cx - 125, cy - 50, cx + 125, cy + 50), fill=very_dark)
        elif view_name == "front_left":
            draw.rectangle((cx - 50, cy - 135, cx + 50, cy + 135), fill=very_dark)
        else:
            draw.polygon([(cx, cy - 130), (cx + 125, cy), (cx, cy + 130), (cx - 125, cy)], fill=very_dark)

        # View-specific high-frequency texture patterns so pHash & ORB cleanly separate views
        pattern = str(style["pattern"])
        seed_shift = (seed * 17 + h[8]) % 29

        if pattern == "h_bars":
            for y in range(cy - 115 + (seed_shift % 12), cy + 115, 28):
                draw.rectangle((cx - 108, y, cx + 108, y + 11), fill=accent_col)
            draw.ellipse((cx - 42, cy - 42, cx + 42, cy + 42), fill=dark_col)
        elif pattern == "v_bars":
            # Distinct concentric arcs + asymmetric triangles (avoid 90-deg rotation symmetry with h_bars)
            for idx, r in enumerate((118, 86, 54)):
                col = accent_col if idx % 2 == 0 else dark_col
                draw.pieslice((cx - r, cy - r, cx + r, cy + r), start=20 + seed_shift, end=230 + seed_shift, fill=col)
            draw.polygon([(cx + 15, cy - 95), (cx + 105, cy - 15), (cx + 25, cy + 55)], fill=accent_col)
        elif pattern == "checker":
            step = 32
            for row, y in enumerate(range(cy - 112, cy + 112, step)):
                for col, x in enumerate(range(cx - 112, cx + 112, step)):
                    if (row + col + seed) % 2 == 0:
                        draw.rectangle((x, y, x + step - 4, y + step - 4), fill=accent_col)
        elif pattern == "diag_pos":
            for k in range(-180, 181, 26):
                draw.line(
                    (cx - 110, cy + k + (seed_shift % 10), cx + 110, cy + k - 120),
                    fill=accent_col,
                    width=8,
                )
            draw.rectangle((cx - 50, cy - 25, cx + 50, cy + 25), fill=dark_col)
        elif pattern == "rings":
            for r in range(125, 20, -24):
                rr = max(10, r - (seed_shift % 8))
                col = accent_col if (r // 24) % 2 == 0 else dark_col
                draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=col, width=7)
        elif pattern == "diag_neg":
            for k in range(-180, 181, 26):
                draw.line(
                    (cx - 110, cy + k - 120, cx + 110, cy + k + (seed_shift % 10)),
                    fill=accent_col,
                    width=8,
                )
        elif pattern == "dots":
            for ang in range(0, 360, 30):
                rad = math.radians(ang + seed_shift)
                for dist in (45, 92):
                    px = int(cx + math.cos(rad) * dist)
                    py = int(cy + math.sin(rad) * dist)
                    draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=accent_col)
        else:
            draw.rectangle((cx - 22, cy - 110, cx + 22, cy + 110), fill=accent_col)
            draw.rectangle((cx - 110, cy - 22, cx + 110, cy + 22), fill=accent_col)

        # Unique seed corner micro-mark inside object so regenerated seeds always differ
        mx = cx - 80 + (h[12] % 140)
        my = cy - 80 + (h[13] % 140)
        draw.rectangle((mx, my, mx + 16, my + 16), fill=dark_col, outline=(255, 255, 255), width=2)

        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


class OpenAICompatibleGateway(AIGateway):
    """OpenAI-compatible image generation endpoint adapter."""

    def __init__(self, api_key: str, base_url: str, model: str = "gpt-image-1") -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model or "gpt-image-1"

    async def generate_view(
        self,
        prompt: str,
        view_name: str,
        reference_images: Optional[list[bytes]] = None,
        seed: int = 0,
        engine_locked: bool = False,
    ) -> bytes:
        self._assert_unlocked(engine_locked)
        if not self._base_url or not self._api_key:
            raise ValueError("AI_BASE_URL and AI_API_KEY are required for openai_compatible provider")

        full_prompt = (
            f"Orthographic studio product photo, {view_name} view, clean white background, "
            f"consistent lighting, object: {prompt or '3D object'}"
        )
        headers = {"Authorization": f"Bearer {self._api_key}"}
        payload = {
            "model": self._model,
            "prompt": full_prompt,
            "size": "512x512",
            "response_format": "b64_json",
        }
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{self._base_url}/images/generations",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()
            b64_data = body["data"][0]["b64_json"]
            return base64.b64decode(b64_data)


class ComfyUIGateway(AIGateway):
    """ComfyUI HTTP API gateway adapter."""

    def __init__(self, base_url: str, api_key: str = "") -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key

    async def generate_view(
        self,
        prompt: str,
        view_name: str,
        reference_images: Optional[list[bytes]] = None,
        seed: int = 0,
        engine_locked: bool = False,
    ) -> bytes:
        self._assert_unlocked(engine_locked)
        if not self._base_url:
            raise ValueError("AI_BASE_URL is required for comfyui provider")

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        payload = {
            "prompt": prompt,
            "view_name": view_name,
            "seed": seed,
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self._base_url}/generate_view",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            return resp.content


def create_ai_gateway(settings: Settings) -> AIGateway:
    provider = settings.ai_provider.strip().lower()
    if provider == "openai_compatible":
        return OpenAICompatibleGateway(
            api_key=settings.ai_api_key,
            base_url=settings.ai_base_url,
            model=settings.ai_model or "gpt-image-1",
        )
    if provider == "comfyui":
        return ComfyUIGateway(
            base_url=settings.ai_base_url,
            api_key=settings.ai_api_key,
        )
    return MockAIGateway()
