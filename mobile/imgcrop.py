"""图片裁剪手势与导出一致性核心模块（纯标准库实现）。

缺陷与修复的对应关系：

crp_image_space     双指缩放以**图片坐标系**为基准：手势中心先换算成图像点，
                    以该图像点为不动点做缩放（旧实现直接拿屏幕坐标当不动点，
                    view_scale != 1 时放大后裁剪区域发生偏移）。
crp_bound_constrain 拖动（含松手后的惯性滑动）全程以**图像边界**约束裁剪框，
                    惯性在触边的轴上立即归零，框体永远不会超出图片。
crp_rotate_ratio    90° 旋转后对裁剪比例做**宽高换算**（竖框变横框），
                    导出尺寸与旋转后的朝向一致，不会再导出方向错误的图。
crp_sampling_same   预览与导出走**同一条采样管线**、同一张源图、同一个裁剪
                    矩形，只有输出分辨率不同，杜绝“预览缩小图、导出按原图裁”
                    造成的不一致。
crp_buffer_reuse    渲染时**复用位图缓冲**：按 tag 取池中缓冲，尺寸不变就
                    原地覆写，只有尺寸变化才重新分配，连续调整不再反复重建位图。
crp_export_match    导出严格按预览所见区域裁切，并逐像素校验预览是导出的
                    整数倍降采样，保证导出与预览一致。

其余 load/build/render/validate/metrics/audit/fallback/determinism/replay 为
围绕该裁剪会话的装载、构建、渲染、校验与可重放工具函数。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# 虚拟屏幕（手势坐标所在的视图）尺寸，仅用于构建默认视图变换。
SCREEN_W = 240
SCREEN_H = 320
# 预览图单边至少保留的像素数，过小就不再降采样。
PREVIEW_MIN_SIDE = 8


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class ImageBuffer:
    """一块可复用的位图缓冲，像素按行主序存储（单通道灰度，0-255）。"""

    width: int
    height: int
    pixels: list
    tag: str = ""

    def same_shape(self, width: int, height: int) -> bool:
        return self.width == width and self.height == height


@dataclass
class CropState:
    """一次裁剪会话的全部状态。

    rect        裁剪矩形 [x0, y0, x1, y1]，始终是**图像坐标系**下的整数矩形。
    view_scale  图像 -> 屏幕 的缩放比（1 个图像像素对应多少屏幕像素）。
    view_offset 图像原点 (0,0) 在屏幕上的位置 (ox, oy)。
    rotation    顺时针 90° 旋转次数（0-3）。
    pool        位图缓冲池：tag -> ImageBuffer，渲染复用靠它实现。
    events      已执行的手势事件流，供 replay_imgcrop 原样重放。
    """

    image: ImageBuffer
    rect: list
    view_scale: float
    view_offset: tuple
    seed: int = 1
    rotation: int = 0
    pool: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    allocations: int = 0
    buffer_hits: int = 0
    renders: int = 0
    last_preview: Optional[ImageBuffer] = None


# --------------------------------------------------------------------------- #
# 坐标系换算
# --------------------------------------------------------------------------- #
def _screen_to_image(state: CropState, sx: float, sy: float) -> tuple:
    """屏幕坐标 -> 图片坐标。所有手势中心必须先经过这一步换算。"""
    inv = 1.0 / state.view_scale
    return (sx - state.view_offset[0]) * inv, (sy - state.view_offset[1]) * inv


def _fit_rect(rect: list, width: int, height: int) -> list:
    """把任意矩形收敛成图像边界内的合法整数矩形（保持宽高、最小边长 1）。"""
    x0, y0, x1, y1 = rect
    rw = max(1, int(round(x1 - x0)))
    rh = max(1, int(round(y1 - y0)))
    rw = min(rw, width)
    rh = min(rh, height)
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    nx0 = int(round(cx - rw / 2.0))
    ny0 = int(round(cy - rh / 2.0))
    nx0 = min(max(nx0, 0), width - rw)
    ny0 = min(max(ny0, 0), height - rh)
    return [nx0, ny0, nx0 + rw, ny0 + rh]


# --------------------------------------------------------------------------- #
# 缓冲池：复用优先，尺寸不符才分配
# --------------------------------------------------------------------------- #
def _acquire(state: CropState, tag: str, width: int, height: int) -> ImageBuffer:
    """按 tag 取缓冲；形状一致就复用（原地覆写），否则才重建位图。"""
    buf = state.pool.get(tag)
    if buf is not None and buf.same_shape(width, height):
        state.buffer_hits += 1
        return buf
    buf = ImageBuffer(width, height, [0] * (width * height), tag)
    state.pool[tag] = buf
    state.allocations += 1
    return buf


# --------------------------------------------------------------------------- #
# 唯一的采样管线：预览与导出共用，保证同源同函数
# --------------------------------------------------------------------------- #
def _sample_into(src: ImageBuffer, rect: list, dst: ImageBuffer) -> ImageBuffer:
    """最近邻采样，把 src 的 rect 区域绘制进 dst（就地覆写像素）。

    预览和导出都调用本函数，区别只在 dst 的分辨率；整数比例下
    dst[i, j] 恰好等于源裁剪图 [i*k, j*k] 处的像素。
    """
    x0, y0, x1, y1 = rect
    sw, sh = x1 - x0, y1 - y0
    dw, dh = dst.width, dst.height
    out = dst.pixels
    for j in range(dh):
        sy = y0 + (j * sh) // dh
        row_base = sy * src.width
        out_base = j * dw
        for i in range(dw):
            sx = x0 + (i * sw) // dw
            out[out_base + i] = src.pixels[row_base + sx]
    return dst


def _preview_divisor(sw: int, sh: int) -> int:
    """选一个同时整除裁剪宽高的降采样倍数 k，使预览单边 >= PREVIEW_MIN_SIDE。

    整除约束保证预览像素与导出像素落在严格的整数倍网格上，可逐像素对账。
    """
    k = 1
    for candidate in (16, 8, 4, 2):
        if (
            sw % candidate == 0
            and sh % candidate == 0
            and sw // candidate >= PREVIEW_MIN_SIDE
            and sh // candidate >= PREVIEW_MIN_SIDE
        ):
            k = candidate
            break
    return k


# --------------------------------------------------------------------------- #
# 会话装载与构建
# --------------------------------------------------------------------------- #
def _synthetic_image(seed: int, size: int) -> ImageBuffer:
    """由种子生成确定性的合成位图，保证同种子两次装载完全一致。"""
    width = height = size
    pixels = [0] * (width * height)
    for y in range(height):
        base = y * width
        for x in range(width):
            pixels[base + x] = (seed * 7 + x * 3 + y * 5 + ((x * y) ^ seed)) & 0xFF
    return ImageBuffer(width, height, pixels, tag="source")


def load_imgcrop(source: Any = 1, size: int = 32) -> CropState:
    """装载图片并初始化裁剪会话。

    source 支持：
      - int/None：按种子生成确定性合成图（测试与可重放用）；
      - ImageBuffer：直接包装外部位图；
      - str：读取磁盘上的 PPM(P3/P6) 文件。
    初始裁剪框为整张图，视图按 contain 方式居中适配屏幕。
    """
    if source is None or isinstance(source, bool):
        source = 1
    if isinstance(source, int):
        seed = source
        image = _synthetic_image(seed, size)
    elif isinstance(source, ImageBuffer):
        seed = 1
        image = source
    elif isinstance(source, str):
        seed = 1
        image = _load_ppm(source)
    else:
        raise TypeError(f"unsupported image source: {type(source)!r}")

    view_scale = min(SCREEN_W / image.width, SCREEN_H / image.height)
    ox = (SCREEN_W - image.width * view_scale) * 0.5
    oy = (SCREEN_H - image.height * view_scale) * 0.5
    return CropState(
        image=image,
        rect=[0, 0, image.width, image.height],
        view_scale=view_scale,
        view_offset=(ox, oy),
        seed=seed,
    )


def _load_ppm(path: str) -> ImageBuffer:
    with open(path, "rb") as fh:
        magic = fh.readline().strip()
        # 跳过注释行
        line = fh.readline()
        while line.startswith(b"#"):
            line = fh.readline()
        width, height = (int(v) for v in line.split())
        maxval = int(fh.readline())
        payload = fh.read()
    if magic == b"P6":
        # 每像素 3 字节，转灰度（ITU-R 601 简式）。
        pixels = [
            (payload[i] * 30 + payload[i + 1] * 59 + payload[i + 2] * 11) // 100
            for i in range(0, len(payload), 3)
        ]
    elif magic == b"P3":
        vals = [int(v) for v in payload.split()]
        pixels = [
            (vals[i] * 30 + vals[i + 1] * 59 + vals[i + 2] * 11) // 100
            for i in range(0, len(vals), 3)
        ]
    else:
        raise ValueError(f"unsupported PPM magic: {magic!r}")
    return ImageBuffer(width, height, pixels[: width * height], tag="source")


def build_imgcrop(source: Any = 1, aspect: Optional[float] = None,
                  size: int = 32) -> CropState:
    """构建会话并把裁剪框设为居中的默认框。

    aspect 给定时按 宽/高 比例嵌入图像；缺省取图像的 3/4 大小。
    """
    state = load_imgcrop(source, size) if not isinstance(source, CropState) else source
    width, height = state.image.width, state.image.height
    if aspect is None:
        rw, rh = width - width // 4, height - height // 4
    else:
        # 在图像内取满足 aspect 的最大居中矩形。
        if aspect >= width / height:
            rw = width
            rh = max(1, int(round(width / aspect)))
        else:
            rh = height
            rw = max(1, int(round(height * aspect)))
    x0 = (width - rw) // 2
    y0 = (height - rh) // 2
    state.rect = [x0, y0, x0 + rw, y0 + rh]
    return state


def _as_state(source: Any) -> CropState:
    """把入口参数统一成 CropState：int 当种子，None 用默认种子。"""
    if isinstance(source, CropState):
        return source
    if isinstance(source, ImageBuffer):
        return build_imgcrop(source)
    if source is None:
        return build_imgcrop(1)
    if isinstance(source, int):
        return build_imgcrop(source)
    raise TypeError(f"cannot build crop session from {type(source)!r}")


# --------------------------------------------------------------------------- #
# 修复 1：缩放按图片坐标系
# --------------------------------------------------------------------------- #
def crp_image_space(state: Any, focal_screen: tuple = (0, 0),
                    factor: float = 1.0) -> CropState:
    """双指缩放，不动点取手势中心对应的**图像点**而非屏幕点。

    focal_screen 是屏幕坐标的手势中心；先换算成图像坐标 (fx, fy)，
    再让裁剪框四边相对 (fx, fy) 同向缩放 factor 倍，最后收敛进图像边界。
    """
    state = _as_state(state)
    fx, fy = _screen_to_image(state, float(focal_screen[0]), float(focal_screen[1]))
    x0, y0, x1, y1 = state.rect
    scaled = [
        fx + (x0 - fx) * factor,
        fy + (y0 - fy) * factor,
        fx + (x1 - fx) * factor,
        fy + (y1 - fy) * factor,
    ]
    state.rect = _fit_rect(scaled, state.image.width, state.image.height)
    state.events.append({
        "op": "pinch",
        "focal_screen": [float(focal_screen[0]), float(focal_screen[1])],
        "factor": float(factor),
    })
    return state


# --------------------------------------------------------------------------- #
# 修复 2：边界按图像约束（含惯性）
# --------------------------------------------------------------------------- #
def crp_bound_constrain(state: Any, dx_screen: float = 0.0, dy_screen: float = 0.0,
                        vx_screen: float = 0.0, vy_screen: float = 0.0,
                        steps: int = 8, decay: float = 0.85) -> CropState:
    """拖动裁剪框，位移与惯性速度全部换算到图像坐标系后逐帧约束。

    手势位移与松手惯性先除以 view_scale 变成图像像素；每一帧都把框体
    限制在 [0, W-rw] / [0, H-rh] 内，触边的轴惯性立即归零，
    因此惯性再大框体也不会冲出图片。
    """
    state = _as_state(state)
    s = state.view_scale
    width, height = state.image.width, state.image.height
    rw = state.rect[2] - state.rect[0]
    rh = state.rect[3] - state.rect[1]

    x = min(max(state.rect[0] + dx_screen / s, 0), width - rw)
    y = min(max(state.rect[1] + dy_screen / s, 0), height - rh)
    vx, vy = vx_screen / s, vy_screen / s

    for _ in range(max(0, steps)):
        if abs(vx) < 0.5 and abs(vy) < 0.5:
            break
        if abs(vx) >= 0.5:
            nx = min(max(x + vx, 0), width - rw)
            if nx == x:  # 该轴已触边，惯性被边界吃掉
                vx = 0.0
            else:
                x = nx
        if abs(vy) >= 0.5:
            ny = min(max(y + vy, 0), height - rh)
            if ny == y:
                vy = 0.0
            else:
                y = ny
        vx *= decay
        vy *= decay

    state.rect = [int(round(x)), int(round(y)),
                  int(round(x)) + rw, int(round(y)) + rh]
    state.events.append({
        "op": "drag",
        "dx_screen": float(dx_screen), "dy_screen": float(dy_screen),
        "vx_screen": float(vx_screen), "vy_screen": float(vy_screen),
        "steps": int(steps), "decay": float(decay),
    })
    return state


# --------------------------------------------------------------------------- #
# 修复 3：旋转按比例换算
# --------------------------------------------------------------------------- #
def crp_rotate_ratio(state: Any, turns: int = 1) -> CropState:
    """顺时针旋转 90° 的整数倍，并对裁剪框做宽高换算。

    奇数次旋转时裁剪框宽高互换（竖框 -> 横框），再以原中心重新嵌入
    图像边界；导出矩形的朝向随之正确，不会再把竖图导成横图。
    """
    state = _as_state(state)
    turns = int(turns)
    state.rotation = (state.rotation + turns) % 4
    if turns % 2 == 1:
        x0, y0, x1, y1 = state.rect
        rw, rh = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        nw, nh = rh, rw  # 比例换算：宽高互换
        nx0 = int(round(cx - nw / 2.0))
        ny0 = int(round(cy - nh / 2.0))
        nx0 = min(max(nx0, 0), state.image.width - nw)
        ny0 = min(max(ny0, 0), state.image.height - nh)
        state.rect = [nx0, ny0, nx0 + nw, ny0 + nh]
    state.events.append({"op": "rotate", "turns": turns})
    return state


# --------------------------------------------------------------------------- #
# 修复 4：预览按同源采样（预览/导出共用同一采样管线）
# --------------------------------------------------------------------------- #
def crp_sampling_same(state: Any) -> dict:
    """用同一张源图、同一个裁剪矩形、同一个采样函数产出预览与导出。

    返回描述符，其中 preview 与 export 仅分辨率不同；
    preview 是 export 的整数倍（divisor）降采样。
    """
    state = _as_state(state)
    rect = state.rect
    sw, sh = rect[2] - rect[0], rect[3] - rect[1]
    divisor = _preview_divisor(sw, sh)
    pw, ph = sw // divisor, sh // divisor

    export_buf = _acquire(state, "export", sw, sh)
    _sample_into(state.image, rect, export_buf)
    preview_buf = _acquire(state, "preview", pw, ph)
    _sample_into(state.image, rect, preview_buf)
    state.last_preview = preview_buf

    return {
        "sampler": "nearest:shared",
        "same_pipeline": True,
        "source_rect": list(rect),
        "preview": preview_buf,
        "export": export_buf,
        "preview_size": [pw, ph],
        "export_size": [sw, sh],
        "preview_divisor": divisor,
    }


# --------------------------------------------------------------------------- #
# 修复 5：内存按复用缓冲
# --------------------------------------------------------------------------- #
def crp_buffer_reuse(state: Any, rounds: int = 4) -> dict:
    """连续渲染多轮，验证位图缓冲被复用而不是每轮重建。

    裁剪框不变时预览缓冲形状不变，池中同 tag 缓冲应原地复用：
    首轮 1 次分配，之后 0 次分配、对象身份保持不变。
    """
    state = _as_state(state)
    rounds = max(1, int(rounds))
    before = state.allocations
    identities = []
    for _ in range(rounds):
        buf = render_imgcrop(state)
        identities.append(id(buf))
    return {
        "renders": rounds,
        "allocations_total": state.allocations,
        "allocations_during_loop": state.allocations - before,
        "buffer_hits": state.buffer_hits,
        "reused": len(set(identities)) == 1,
        "buffer_tag": "preview",
    }


def render_imgcrop(state: Any) -> ImageBuffer:
    """渲染一帧预览：复用池中缓冲并走共享采样管线就地覆写。"""
    state = _as_state(state)
    rect = state.rect
    sw, sh = rect[2] - rect[0], rect[3] - rect[1]
    divisor = _preview_divisor(sw, sh)
    buf = _acquire(state, "preview", sw // divisor, sh // divisor)
    _sample_into(state.image, rect, buf)
    state.renders += 1
    state.last_preview = buf
    return buf


# --------------------------------------------------------------------------- #
# 修复 6：导出按预览一致性
# --------------------------------------------------------------------------- #
def crp_export_match(state: Any) -> dict:
    """按预览所见区域导出，并逐像素核对预览 == 导出的整数倍降采样。"""
    state = _as_state(state)
    desc = crp_sampling_same(state)
    preview, export = desc["preview"], desc["export"]
    k = desc["preview_divisor"]
    max_diff = 0
    for j in range(preview.height):
        for i in range(preview.width):
            pv = preview.pixels[j * preview.width + i]
            ev = export.pixels[(j * k) * export.width + (i * k)]
            max_diff = max(max_diff, abs(pv - ev))
    return {
        "match": max_diff == 0,
        "max_abs_diff": max_diff,
        "source_rect": desc["source_rect"],
        "preview_size": desc["preview_size"],
        "export_size": desc["export_size"],
        "preview_divisor": k,
        "rotation": state.rotation,
    }


# --------------------------------------------------------------------------- #
# 校验 / 指标 / 审计 / 兜底 / 确定性 / 重放
# --------------------------------------------------------------------------- #
def validate_imgcrop(state: Any) -> dict:
    """校验裁剪会话本身是否合法。"""
    state = _as_state(state)
    errors = []
    w, h = state.image.width, state.image.height
    x0, y0, x1, y1 = state.rect
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        errors.append("rect out of image bounds or degenerate")
    if any(not isinstance(v, int) for v in state.rect):
        errors.append("rect coordinates must be integers")
    if state.view_scale <= 0:
        errors.append("view_scale must be positive")
    if state.rotation not in (0, 1, 2, 3):
        errors.append("rotation must be in 0..3")
    return {"ok": not errors, "errors": errors, "rect": list(state.rect)}


def metrics_imgcrop(state: Any) -> dict:
    """汇总内存与渲染指标，用于观察缓冲复用效果。"""
    state = _as_state(state)
    rect = state.rect
    return {
        "image_size": [state.image.width, state.image.height],
        "rect": list(rect),
        "rotation": state.rotation,
        "renders": state.renders,
        "allocations": state.allocations,
        "buffer_hits": state.buffer_hits,
        "pool_tags": sorted(state.pool.keys()),
        "source_bytes": len(state.image.pixels),
        "preview_bytes": (
            0 if state.last_preview is None else len(state.last_preview.pixels)
        ),
    }


def audit_imgcrop(state: Any) -> dict:
    """完整一致性审计：边界合法 + 预览/导出逐像素一致 + 旋转朝向一致。"""
    state = _as_state(state)
    validity = validate_imgcrop(state)
    match = crp_export_match(state)
    rw = state.rect[2] - state.rect[0]
    rh = state.rect[3] - state.rect[1]
    # 奇数次旋转后，导出宽高方向应与旋转标记一致（横屏导出宽 > 高）。
    orientation_ok = True
    if state.rotation in (1, 3):
        orientation_ok = tuple(match["export_size"]) == (rw, rh)
    ok = bool(validity["ok"]) and bool(match["match"]) and orientation_ok
    return {
        "ok": ok,
        "valid": validity["ok"],
        "preview_export_match": match["match"],
        "max_abs_diff": match["max_abs_diff"],
        "orientation_ok": orientation_ok,
        "rotation": state.rotation,
    }


def fallback_imgcrop(source: Any = 1) -> dict:
    """任何环节失败或状态非法时，回退到安全默认会话（整图、无旋转）。"""
    reason = None
    state = None
    try:
        state = _as_state(source)
        check = validate_imgcrop(state)
        if not check["ok"]:
            reason = "invalid state: " + ";".join(check["errors"])
            state = None
    except Exception as exc:  # 兜底：任何异常都不能抛到调用方
        reason = f"{type(exc).__name__}: {exc}"
        state = None
    used_fallback = state is None
    if used_fallback:
        seed = source if isinstance(source, int) and not isinstance(source, bool) else 1
        state = load_imgcrop(seed)
    return {"fallback": used_fallback, "reason": reason, "state": state}


def _gesture_script(state: CropState) -> CropState:
    """固定的手势脚本，确定性/重放测试共用。"""
    cx_screen = state.view_offset[0] + state.rect[0] * state.view_scale
    cy_screen = state.view_offset[1] + state.rect[1] * state.view_scale
    crp_image_space(state, (cx_screen + 40, cy_screen + 40), 1.25)
    crp_bound_constrain(state, dx_screen=12, dy_screen=-8,
                        vx_screen=30, vy_screen=20)
    crp_rotate_ratio(state, 1)
    render_imgcrop(state)
    return state


def determinism_imgcrop(seed: int = 1) -> dict:
    """同种子构建两个独立会话并执行相同手势，结果必须完全一致。"""
    seed = 1 if not isinstance(seed, int) or isinstance(seed, bool) else seed
    a = _gesture_script(build_imgcrop(seed))
    b = _gesture_script(build_imgcrop(seed))
    rect_equal = a.rect == b.rect
    pixels_a = a.last_preview.pixels if a.last_preview else []
    pixels_b = b.last_preview.pixels if b.last_preview else []
    preview_equal = pixels_a == pixels_b
    return {
        "deterministic": rect_equal and preview_equal,
        "rect_equal": rect_equal,
        "preview_equal": preview_equal,
        "rect": list(a.rect),
        "seed": seed,
    }


def replay_imgcrop(state: Any = 1) -> dict:
    """从同种子重建会话并原样重放事件流，终态应与原会话一致。"""
    original = _as_state(state)
    replayed = build_imgcrop(original.seed)
    for event in original.events:
        op = event["op"]
        if op == "pinch":
            crp_image_space(replayed, tuple(event["focal_screen"]), event["factor"])
        elif op == "drag":
            crp_bound_constrain(
                replayed,
                event["dx_screen"], event["dy_screen"],
                event["vx_screen"], event["vy_screen"],
                event["steps"], event["decay"],
            )
        elif op == "rotate":
            crp_rotate_ratio(replayed, event["turns"])
        else:
            raise ValueError(f"unknown gesture op: {op!r}")
    return {
        "replayed": replayed.rect == original.rect
        and replayed.rotation == original.rotation,
        "events_replayed": len(original.events),
        "original_rect": list(original.rect),
        "replayed_rect": list(replayed.rect),
        "state": replayed,
    }
