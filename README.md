# pairwise-image-crop-gesture

## 领域

应用开发

## 主题

图片裁剪手势与导出一致性

## 说明

缩放按图片坐标系、边界按图像约束、导出按预览一致性。

## 目录

- `mobile/__init__.py`
- `mobile/imgcrop.py`：裁剪会话核心模块（15 个入口函数，纯标准库实现）
- `tests/test_imgcrop.py`：15 个参数化契约用例
- `tests/test_behavior.py`：六处缺陷修复的行为级用例（缩放坐标系、边界惯性、
  旋转比例换算、同源采样、缓冲复用、导出一致性）以及确定性/重放/兜底用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

## 修复对应关系

| 函数 | 修复点 |
| --- | --- |
| `crp_image_space` | 双指缩放以手势中心换算后的**图像坐标**为不动点，`view_scale != 1` 时不再偏移 |
| `crp_bound_constrain` | 拖动与惯性位移换算到图像坐标系后逐帧约束，触边轴惯性归零，框体不出图 |
| `crp_rotate_ratio` | 90° 旋转后裁剪框宽高互换，导出尺寸方向与旋转朝向一致 |
| `crp_sampling_same` | 预览与导出共用同一采样函数、同一源图与裁剪矩形，仅分辨率不同 |
| `crp_buffer_reuse` | 按 tag 复用位图缓冲，形状不变则原地覆写，连续调整不再反复重建位图 |
| `crp_export_match` | 按预览区域导出并逐像素核对预览为导出的整数倍降采样 |

初始状态：15 个用例全部失败。当前状态：全部通过（24 个用例）。
