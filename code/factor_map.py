"""Factor families: which unit (branch) each factor feature belongs to."""
FAMILIES = {
    "sensor & pola di dalam lot": lambda n: n.startswith(("pola: wafer jarang", "pola: chamber", "pola: tren", "pola: wafer awal", "sensor", "chamber terburuk", "wafer terburuk (sensor)")),
    "peta wafer (inspeksi)": lambda n: "peta" in n,
    "konteks: batch material": lambda n: n == "konteks: batch",
    "konteks: umur PM": lambda n: n == "konteks: umur PM",
    "konteks: waktu": lambda n: n in ("konteks: week", "konteks: waktu (minggu)"),
    "konteks: route step": lambda n: n.startswith("konteks: route"),
    "konteks: tool/produk/recipe": lambda n: n in ("konteks: tool", "konteks: product", "konteks: recipe"),
}
