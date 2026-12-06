def benchmark_summary(rows):
    if not rows:
        return {"status": "No benchmark results"}
    average_times = [float(row["Average ms"]) for row in rows if "Average ms" in row]
    if average_times:
        fastest = min(rows, key=lambda row: float(row.get("Average ms", float("inf"))))
        return {"status": "completed", "fastest_model": fastest.get("Model")}
    if "Time ms" in rows[0]:
        fastest = min(rows, key=lambda row: float(row.get("Time ms", float("inf"))))
        return {"status": "completed", "fastest_algorithm": fastest.get("Algorithm")}
    return {"status": "completed"}
