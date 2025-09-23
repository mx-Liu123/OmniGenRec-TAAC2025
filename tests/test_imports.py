def test_can_import_all():
    import importlib
    for m in [
        'dataset',
        'model',
        'infer',
        'main',
        'muon',
        'valid_hr_ndcg',
    ]:
        importlib.import_module(m)
