"""Generate deterministic bilingual positive and negative tool-use SFT records offline."""

from __future__ import annotations
import json, random
from collections.abc import Iterator
from ai_training.sandbox.dispatch_tool_call import DEFAULT_TOOLS, dispatch_tool_call
from ai_training.sandbox.lookup_fixture import FIXTURES

SYS_DEFAULT, TOOLS_JSON = "You are a helpful assistant.", json.dumps(DEFAULT_TOOLS)
SYS_EN = "You are a helpful bilingual assistant. Call tools only when external lookup or exact arithmetic is needed."
SYS_ID = "Anda adalah asisten dwibahasa yang membantu. Gunakan alat hanya saat perhitungan tepat atau pencarian diperlukan."
CALC_EN = ("Compute {expr}.", "What is {expr}?", "Compute {expr} using the calculator tool.", "Calculate the exact value of {expr}.")
CALC_ID = ("Hitung {expr}.", "Berapa hasil {expr}?", "Hitung nilai tepat dari {expr}.", "Hitung {expr} memakai alat calculator.")
W_EN, D_EN = ("Check the current weather conditions for {q}.", "What is the current weather in {q}?", "Check weather conditions for {q} using the lookup tool.", "Look up current weather in {q}."), ("Look up documentation about {q} using the lookup tool.", "Look up the internal docs summary for {q}.", "Find documentation about {q}.", "Check internal docs for {q}.")
W_ID, D_ID = ("Cek kondisi cuaca {q} saat ini.", "Bagaimana kondisi cuaca di {q}?", "Cari info cuaca terbaru untuk {q}.", "Periksa cuaca {q} memakai alat lookup."), ("Cari dokumentasi tentang {q}.", "Cari ringkasan dokumentasi tentang {q}.", "Temukan info dokumentasi untuk {q}.", "Periksa dokumentasi internal tentang {q}.")
CONCEPT_TOPICS: tuple[tuple[str, str, str, str], ...] = (
    ("hash tables", "tabel hash", "Hash tables map keys to buckets via a hash function for average O(1) lookup.", "Tabel hash memetakan kunci ke bucket lewat fungsi hash agar pencarian rata-rata O(1)."),
    ("binary search", "pencarian biner", "Binary search halves a sorted array each step to locate a target in O(log n) time.", "Pencarian biner membagi dua larik terurut di tiap langkah untuk mencari target dalam O(log n)."),
    ("garbage collection", "pengumpulan sampah memori", "Garbage collection automatically reclaims unreachable heap objects to prevent memory leaks.", "Pengumpulan sampah memori membebaskan objek heap yang tidak lagi terjangkau agar memori aman."),
    ("idempotent HTTP methods", "metode HTTP idempoten", "An idempotent HTTP method like PUT or DELETE produces the same server state if repeated.", "Metode HTTP idempoten seperti PUT atau DELETE memberi status server sama meski diulang."),
    ("database indexing", "indeks basis data", "A B-tree index speeds up range and equality queries at the cost of extra write overhead.", "Indeks B-tree mempercepat kueri rentang dan kesamaan dengan tambahan biaya saat penulisan."),
    ("TCP handshakes", "jabat tangan TCP", "TCP establishes reliable connections via a three-way SYN, SYN-ACK, and ACK handshake.", "TCP membangun koneksi andal melalui jabat tangan tiga arah SYN, SYN-ACK, dan ACK."),
    ("recursion and base cases", "rekursi dan kasus dasar", "Every recursive function requires a reachable base case so the call stack terminates safely.", "Setiap fungsi rekursif membutuhkan kasus dasar agar tumpukan panggilan berhenti dengan aman."),
    ("immutable data structures", "struktur data tak berubah", "Immutable structures avoid unintended aliasing mutations and simplify concurrent state sharing.", "Struktur tak berubah mencegah mutasi tak terduga dan menyederhanakan berbagi status paralel."),
    ("unit test isolation", "isolasi pengujian unit", "Isolated unit tests avoid shared mutable state so failures pinpoint one deterministic defect.", "Pengujian unit terisolasi menghindari status bersama agar kegagalan menunjuk satu bug pasti."),
    ("UTF-8 character encoding", "pengodean karakter UTF-8", "UTF-8 encodes Unicode code points in one to four bytes while preserving full ASCII compatibility.", "UTF-8 mengodekan karakter Unicode dalam satu hingga empat byte sambil tetap kompatibel ASCII."),
    ("deadlock prevention", "pencegahan deadlock", "Acquiring locks in a strict global order prevents circular wait conditions and deadlocks.", "Mengambil kunci dalam urutan global yang ketat mencegah tunggu melingkar dan deadlock."),
    ("LRU cache eviction", "kebijakan eviksi cache LRU", "Least Recently Used eviction removes the stalest entry when a bounded cache reaches capacity.", "Eviksi LRU menghapus entri paling lama tidak dipakai saat kapasitas cache penuh."),
)
NEG_FRAMES_EN = ("Explain {t} {c}.", "What is the purpose of {t} {c}?", "Summarize how {t} works {c}.", "Why do engineers use {t} {c}?", "Give a concise overview of {t} {c}.", "Describe the main trade-off of {t} {c}.", "How would you teach {t} {c}?", "State the core principle of {t} {c}.")
NEG_FRAMES_ID = ("Jelaskan {t} {c}.", "Apa manfaat utama {t} {c}?", "Ringkas cara kerja {t} {c}.", "Mengapa tim memakai {t} {c}?", "Berikan gambaran singkat {t} {c}.", "Uraikan prinsip dasar {t} {c}.", "Bagaimana mengenalkan {t} {c}?", "Sebutkan tujuan inti {t} {c}.")
CTX_EN, CTX_ID = ("in backend services", "in distributed systems", "during code reviews", "in CLI utilities", "for software teams"), ("pada layanan backend", "pada sistem terdistribusi", "saat tinjauan kode", "pada utilitas CLI", "bagi tim rekayasa")


def iter_tool_sft_records(mode: str, *, seed: int = 42, epoch: int = 0) -> Iterator[dict[str, object]]:
    if mode not in ("positive", "negative") or isinstance(seed, bool) or not isinstance(seed, int) or isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Invalid mode, seed, or epoch for iter_tool_sft_records")
    def make_calc(rng: random.Random, kind: int) -> tuple[str, int]:
        a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 99)
        return ((f"{a} + {b}", a + b), (f"{a} * {b}", a * b), (f"({a} + {b}) * {c}", (a + b) * c), (f"({a} * {b}) - {c}", (a * b) - c))[kind % 4]
    def mk_rec(is_id: bool, user: str, exchanges: list[dict[str, object]], f_think: str, reply: str, rg: str | None = None, r_mode: str = "think", sys_idx: int = 0) -> dict[str, object]:
        exs = [{**ex, "think": ""} for ex in exchanges] if r_mode == "no_think" else exchanges
        ft = "" if r_mode == "no_think" else f_think
        sys_p = (SYS_ID if is_id else SYS_EN) if sys_idx % 4 == 0 else SYS_DEFAULT
        rec: dict[str, object] = {"mode": r_mode, "system": sys_p, "tools": json.loads(TOOLS_JSON), "turns": [{"user": user, "tool_exchanges": exs, "final_think": ft, "reply": reply[:140]}]}
        if rg is not None:
            rec["_route_group"] = rg
        return rec
    def build_positive() -> list[dict[str, object]]:
        rng, recs, seen = random.Random((seed ^ 0x51A7) + epoch * 104729), [], set()
        fixtures = [(dom, q) for dom, table in FIXTURES.items() for q in table]
        fix_res = {(d, q): dispatch_tool_call({"id": "c1", "name": "lookup_fixture", "arguments": {"domain": d, "query": q}})["result"] for d, q in fixtures}
        for idx in range(2200):
            expr, val = make_calc(rng, (idx // 4) + idx)
            while expr in seen:
                expr, val = make_calc(rng, rng.randrange(4))
            seen.add(expr)
            c1, o1 = {"id": "c1", "name": "calculator", "arguments": {"expr": expr}}, {"id": "c1", "name": "calculator", "status": "ok", "result": val}
            is_id, rm = (idx % 2) == 1, ("think" if (idx // 2) % 2 == 0 else "no_think")
            user = (CALC_ID if is_id else CALC_EN)[(idx // 4) % 4].format(expr=expr)
            th = "Gunakan alat calculator untuk hasil tepat." if is_id else "Use calculator for an exact arithmetic result."
            reply = f"Hasil perhitungan tepat dari {expr} adalah {val}." if is_id else f"The exact value of {expr} computed by calculator is {val}."
            recs.append(mk_rec(is_id, user, [{"think": th, "tool_calls": [c1], "outputs": [o1]}], "Laporkan hasil alat secara ringkas." if is_id else "Report the verified tool result concisely.", reply, None, rm, (idx // 4) + idx))
        for idx in range(1000):
            dom, q = fixtures[idx % len(fixtures)]
            res = dict(fix_res[(dom, q)])
            c1, o1 = {"id": "c1", "name": "lookup_fixture", "arguments": {"domain": dom, "query": q}}, {"id": "c1", "name": "lookup_fixture", "status": "ok", "result": res}
            is_id, var, rm = (idx % 2) == 1, idx // len(fixtures), ("think" if (idx // 2) % 2 == 0 else "no_think")
            base = ((W_ID if is_id else W_EN) if dom == "weather" else (D_ID if is_id else D_EN))[(var // 4) % 4].format(q=q)
            lbl = ("catatan" if is_id else "request") if dom == "weather" else ("referensi" if is_id else "reference")
            user = base if var < 16 else f"{base[:-1]} ({lbl} #{var + 1}){base[-1]}"
            reply = (f"Cuaca di {res['city']} saat ini {res['condition']} dengan suhu {res['temp_c']} C." if is_id else f"Current weather in {res['city']} is {res['condition']} at {res['temp_c']} degrees C.") if dom == "weather" else (f"Dokumentasi {res['topic']}: {res['summary']}" if is_id else f"Docs for {res['topic']}: {res['summary']}")
            recs.append(mk_rec(is_id, user, [{"think": "Cari data di fixture lokal." if is_id else "Query the offline fixture store.", "tool_calls": [c1], "outputs": [o1]}], "Sampaikan data fixture dengan akurat." if is_id else "Present the fixture lookup accurately.", reply, f"fixture:{dom}:{q}", rm, (idx // 4) + idx))
        for idx in range(1000):
            dom, q = fixtures[idx % len(fixtures)]
            expr, val = make_calc(rng, (idx // 4) + idx)
            res = dict(fix_res[(dom, q)])
            c1, c2 = {"id": "c1", "name": "calculator", "arguments": {"expr": expr}}, {"id": "c2", "name": "lookup_fixture", "arguments": {"domain": dom, "query": q}}
            o1, o2 = {"id": "c1", "name": "calculator", "status": "ok", "result": val}, {"id": "c2", "name": "lookup_fixture", "status": "ok", "result": res}
            is_id, rm = (idx % 2) == 1, ("think" if (idx // 2) % 2 == 0 else "no_think")
            user = f"Hitung {expr} dan cek data {dom} untuk {q} sekaligus." if is_id else f"Compute {expr} and look up {dom} info for {q} together."
            info = f"{res['temp_c']} C ({res['condition']})" if dom == "weather" else str(res["topic"])
            reply = f"Hasil {expr} adalah {val}, dan data {q} menunjukkan {info}." if is_id else f"Result for {expr} is {val}, and lookup for {q} reports {info}."
            recs.append(mk_rec(is_id, user, [{"think": "Panggil kedua alat secara paralel." if is_id else "Invoke both tools in parallel.", "tool_calls": [c1, c2], "outputs": [o1, o2]}], "Gabungkan kedua hasil alat." if is_id else "Combine both verified outputs.", reply, f"fixture:{dom}:{q}", rm, (idx // 4) + idx))
        cities = list(FIXTURES["weather"])
        for idx in range(800):
            city, delta, is_f = cities[(idx // 8) % len(cities)], rng.randint(2, 45), (idx % 2) == 0
            res = dict(fix_res[("weather", city)])
            temp_c = int(res["temp_c"])
            expr, val = (f"({temp_c} * 9) / 5 + 32", (temp_c * 9) / 5 + 32) if is_f else (f"{temp_c} + {delta}", temp_c + delta)
            c1, o1 = {"id": "c1", "name": "lookup_fixture", "arguments": {"domain": "weather", "query": city}}, {"id": "c1", "name": "lookup_fixture", "status": "ok", "result": res}
            c2, o2 = {"id": "c2", "name": "calculator", "arguments": {"expr": expr}}, {"id": "c2", "name": "calculator", "status": "ok", "result": val}
            is_id, rm = ((idx // 2) % 2) == 1, ("think" if (idx // 4) % 2 == 0 else "no_think")
            tag = "" if idx < 32 else (f" (sesi #{idx + 1})" if is_id else f" (case #{idx + 1})")
            if is_f:
                user = f"Cari suhu {city} lalu konversi ke Fahrenheit{tag}." if is_id else f"Find the temperature in {city} and convert it to Fahrenheit{tag}."
                reply = f"Suhu {res['city']} {temp_c} C setara dengan {val} F." if is_id else f"{res['city']} is {temp_c} C, which equals {val} degrees F."
            else:
                user = f"Cek suhu {city} lalu tambahkan {delta} derajat{tag}." if is_id else f"Look up the temperature in {city} and add {delta} degrees{tag}."
                reply = f"Suhu {res['city']} {temp_c} C ditambah {delta} menjadi {val} C." if is_id else f"{res['city']} at {temp_c} C plus {delta} degrees equals {val} C."
            exs = [{"think": "Ambil suhu kota dulu." if is_id else "Look up the city temperature first.", "tool_calls": [c1], "outputs": [o1]}, {"think": "Hitung nilai lanjutan dari suhu." if is_id else "Run follow-up arithmetic on the temperature.", "tool_calls": [c2], "outputs": [o2]}]
            recs.append(mk_rec(is_id, user, exs, "Jawab berdasarkan dua langkah alat." if is_id else "Answer from both chained tool results.", reply, f"fixture:weather:{city}", rm, (idx // 32) + (idx // 8) + idx))
        return recs
    def build_negative() -> list[dict[str, object]]:
        recs: list[dict[str, object]] = []
        for idx, (t_en, t_id, a_en, a_id) in enumerate(CONCEPT_TOPICS):
            for c_i, (ce, ci) in enumerate(zip(CTX_EN, CTX_ID)):
                for f_i, (fe, fi) in enumerate(zip(NEG_FRAMES_EN, NEG_FRAMES_ID)):
                    rm, k = ("think" if (idx + c_i + f_i) % 2 == 0 else "no_think"), len(recs)
                    recs.append(mk_rec(False, fe.format(t=t_en, c=ce), [], "Conceptual question; answer directly without tools.", a_en, r_mode=rm, sys_idx=(k // 4) + k))
                    recs.append(mk_rec(True, fi.format(t=t_id, c=ci), [], "Pertanyaan konseptual; jawab langsung tanpa alat.", a_id, r_mode=rm, sys_idx=((k + 1) // 4) + k + 1))
        return recs
    pool = build_positive() if mode == "positive" else build_negative()
    order = list(range(len(pool)))
    random.Random(seed + epoch * 7919).shuffle(order)
    return (pool[i] for i in order)
