# ua_core (Rust)

Прискорення `search3d` для `uahybrid.planners.ua3d`. Python-версія — еталон і запасний варіант.

    pip install maturin
    cd rust/ua_core && maturin develop --release

Перевірка: `pytest tests/test_ua3d_rust.py` (пропускається, якщо модуль не зібраний).
На aarch64 (Radxa) збирати на самій платі тією ж командою (потрібні rustup і maturin).
