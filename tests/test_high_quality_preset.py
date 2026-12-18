from types import SimpleNamespace

from da3d.config import (
    HQ_INPUT_SIZE,
    HQ_MAX_RES,
    HQ_METRIC_DEPTH_SCALE,
    HQ_SOR_NEIGHBORS,
    HQ_SOR_STD_RATIO,
    HQ_SUBSAMPLE,
    apply_high_quality_preset,
)


def test_high_quality_preset_enables_metric_before_model_loading():
    args = SimpleNamespace(
        high_quality=True,
        metric=False,
        max_res=480,
        input_size=518,
        subsample=3,
        metric_depth_scale=0.005,
        sor_neighbors=50,
        sor_std_ratio=1.0,
    )

    assert apply_high_quality_preset(args) is True
    assert args.metric is True
    assert args.max_res == HQ_MAX_RES
    assert args.input_size == HQ_INPUT_SIZE
    assert args.subsample == HQ_SUBSAMPLE
    assert args.metric_depth_scale == HQ_METRIC_DEPTH_SCALE
    assert args.sor_neighbors == HQ_SOR_NEIGHBORS
    assert args.sor_std_ratio == HQ_SOR_STD_RATIO


def test_high_quality_preset_leaves_normal_mode_unchanged():
    args = SimpleNamespace(high_quality=False, metric=False, max_res=480)

    assert apply_high_quality_preset(args) is False
    assert vars(args) == {'high_quality': False, 'metric': False, 'max_res': 480}
