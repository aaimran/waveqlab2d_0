import app
import fd_2d as FD


def test_app_fd_options_follow_registry():
    fd_options = app.fd_type_options()
    by_value = {option['value']: option for option in fd_options}

    assert tuple(by_value) == FD.PLANNED_FD_TYPES
    assert by_value[FD.FD_CENTRAL]['disabled'] is False
    assert by_value[FD.FD_UPWIND]['disabled'] is False
    assert by_value[FD.FD_UPWIND_DRP]['disabled'] is False

    central_orders = app.fd_order_options(FD.FD_CENTRAL)
    assert [option['value'] for option in central_orders] == ['2', '4', '6']
    assert all(option['disabled'] is False for option in central_orders)

    upwind_orders = app.fd_order_options(FD.FD_UPWIND)
    assert [option['value'] for option in upwind_orders] == ['4', '5', '6', '7']
    assert all(option['disabled'] is False for option in upwind_orders)

    drp_orders = app.fd_order_options(FD.FD_UPWIND_DRP)
    assert [option['value'] for option in drp_orders] == ['4', '5', '6', '7']
    assert all(option['disabled'] is False for option in drp_orders)


def test_app_generated_input_preserves_fd_settings():
    params = dict(app.DEFAULTS)
    params.update({
        'fd_type': FD.FD_CENTRAL,
        'sbp_family': FD.SBP_DIAGONAL,
        'fd_order': 4,
        'output_timing': False,
    })
    content = app.generate_infile_content(params)

    assert 'fd_type = central' in content
    assert 'sbp_family = diagonal' in content
    assert 'fd_order = 4' in content
    assert 'order = 4' in content
    assert 'output_timing = false' in content
    assert app.parse_infile_content(content)['output_timing'] is False


def test_app_exposes_output_timing_control():
    callback_text = repr(app.app.callback_map)

    assert 'select-output-timing.value' in callback_text
