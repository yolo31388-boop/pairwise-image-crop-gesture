"""六处缺陷修复的行为级验证（契约测试只验证返回非 None）。"""

import pytest

import mobile.imgcrop as mod
from mobile.imgcrop import (
    build_imgcrop,
    crp_image_space,
    crp_bound_constrain,
    crp_rotate_ratio,
    crp_sampling_same,
    crp_buffer_reuse,
    crp_export_match,
    determinism_imgcrop,
    replay_imgcrop,
    fallback_imgcrop,
    validate_imgcrop,
    audit_imgcrop,
)


def test_pinch_uses_image_coordinate_anchor():
    """缩放不动点必须是手势中心对应的图像点，view_scale != 1 时也不偏移。"""
    state = build_imgcrop(1, size=32)
    # 用一个足够小的居中矩形，保证 factor=2 后仍在图像内、不被边界收敛干扰。
    state.rect = [10, 10, 22, 22]
    # 选一个图像内部点作为手势中心。
    fx, fy = 14, 17
    sx = state.view_offset[0] + fx * state.view_scale
    sy = state.view_offset[1] + fy * state.view_scale

    x0, y0, x1, y1 = state.rect
    rel_before = ((fx - x0) / (x1 - x0), (fy - y0) / (y1 - y0))

    crp_image_space(state, (sx, sy), 2.0)

    nx0, ny0, nx1, ny1 = state.rect
    rel_after = ((fx - nx0) / (nx1 - nx0), (fy - ny0) / (ny1 - ny0))
    assert rel_after == pytest.approx(rel_before, abs=1e-9)

    # 直接核对图像坐标公式：新边 = focal + (旧边 - focal) * 2
    assert nx0 == round(fx + (x0 - fx) * 2.0)
    assert ny0 == round(fy + (y0 - fy) * 2.0)
    # 对照：若错误地以屏幕坐标为不动点，结果会不同（view_scale=7.5）。
    assert state.view_scale != 1.0


def test_pinch_never_leaves_image():
    state = build_imgcrop(2, size=32)
    sx = state.view_offset[0] + 10
    sy = state.view_offset[1] + 10
    for factor in (0.1, 5.0, 10.0):
        crp_image_space(state, (sx, sy), factor)
        x0, y0, x1, y1 = state.rect
        assert 0 <= x0 < x1 <= state.image.width
        assert 0 <= y0 < y1 <= state.image.height


def test_drag_inertia_stays_constrained_to_image():
    """即使惯性巨大，连续多帧滑动后框体仍严格在图像边界内。"""
    state = build_imgcrop(3, size=32)
    crp_bound_constrain(state, dx_screen=0, dy_screen=0,
                        vx_screen=10_000, vy_screen=-10_000, steps=40)
    x0, y0, x1, y1 = state.rect
    w, h = state.image.width, state.image.height
    assert 0 <= x0 and x1 <= w and 0 <= y0 and y1 <= h

    # 反复朝各个方向甩，任何一次之后都不能越界。
    for vx, vy in ((9999, 0), (-9999, 0), (0, 9999), (0, -9999),
                   (9999, 9999), (-9999, -9999)):
        crp_bound_constrain(state, vx_screen=vx, vy_screen=vy, steps=20)
        x0, y0, x1, y1 = state.rect
        assert 0 <= x0 and x1 <= w and 0 <= y0 and y1 <= h

    # 触边后继续沿该轴甩，位置钉死在边界上（惯性已被吃掉），且框宽不变。
    state = build_imgcrop(3, size=32)
    width_before = state.rect[2] - state.rect[0]
    crp_bound_constrain(state, vx_screen=10_000, steps=30)
    pinned = state.rect[0]
    crp_bound_constrain(state, vx_screen=10_000, steps=30)
    assert state.rect[0] == pinned
    assert state.rect[2] - state.rect[0] == width_before


def test_rotation_swaps_aspect_and_export_orientation():
    """90° 旋转后裁剪比例宽高换算，导出尺寸方向正确。"""
    state = build_imgcrop(4, aspect=0.5, size=32)  # 竖框：宽 < 高
    rw = state.rect[2] - state.rect[0]
    rh = state.rect[3] - state.rect[1]
    assert rw < rh

    crp_rotate_ratio(state, 1)
    nw = state.rect[2] - state.rect[0]
    nh = state.rect[3] - state.rect[1]
    assert (nw, nh) == (rh, rw)  # 竖框 -> 横框
    assert state.rotation == 1

    result = crp_export_match(state)
    assert result["match"]
    assert tuple(result["export_size"]) == (nw, nh)  # 导出为横图
    assert audit_imgcrop(state)["ok"]

    # 旋转四次回到原比例。
    crp_rotate_ratio(state, 3)
    assert state.rotation == 0
    assert (state.rect[2] - state.rect[0],
            state.rect[3] - state.rect[1]) == (rw, rh)


def test_preview_and_export_share_sampling_pipeline():
    state = build_imgcrop(5, size=32)
    desc = crp_sampling_same(state)
    assert desc["same_pipeline"] is True
    k = desc["preview_divisor"]
    preview, export = desc["preview"], desc["export"]
    assert k >= 1
    assert export.width == preview.width * k
    assert export.height == preview.height * k
    # 预览像素必须严格等于导出图整数倍网格上的像素。
    for j in range(preview.height):
        for i in range(preview.width):
            assert preview.pixels[j * preview.width + i] == \
                export.pixels[(j * k) * export.width + i * k]


def test_repeated_renders_reuse_buffer():
    state = build_imgcrop(6, size=32)
    first = id(mod.render_imgcrop(state))
    info = crp_buffer_reuse(state, rounds=5)
    assert info["reused"] is True
    assert info["allocations_during_loop"] == 0
    assert info["buffer_hits"] >= 5
    assert id(mod.render_imgcrop(state)) == first


def test_export_matches_preview_pixel_for_pixel():
    state = build_imgcrop(7, size=32)
    result = crp_export_match(state)
    assert result["match"] is True
    assert result["max_abs_diff"] == 0
    assert result["source_rect"] == state.rect


def test_determinism_and_replay():
    d = determinism_imgcrop(11)
    assert d["deterministic"] is True
    assert d["rect_equal"] and d["preview_equal"]

    state = build_imgcrop(11)
    crp_image_space(state, (state.view_offset[0] + 30,
                            state.view_offset[1] + 40), 1.3)
    crp_bound_constrain(state, dx_screen=5, vy_screen=15)
    crp_rotate_ratio(state, 1)
    r = replay_imgcrop(state)
    assert r["replayed"] is True
    assert r["events_replayed"] == 3


def test_fallback_and_validation_pipeline():
    assert validate_imgcrop(build_imgcrop(1))["ok"]
    fb = fallback_imgcrop(1)
    assert fb["fallback"] is False and validate_imgcrop(fb["state"])["ok"]

    bad = fb["state"]
    bad.rect = [5, 5, 2, 2]  # 人为制造非法矩形
    recovered = fallback_imgcrop(bad)
    assert recovered["fallback"] is True
    assert validate_imgcrop(recovered["state"])["ok"]

    broken = fallback_imgcrop(object())
    assert broken["fallback"] is True
    assert validate_imgcrop(broken["state"])["ok"]
