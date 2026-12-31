"""Generate deterministic bilingual positive and negative tool-use SFT records offline."""

from __future__ import annotations

import copy, random
from collections.abc import Iterator

from ai_training.sandbox.dispatch_tool_call import DEFAULT_TOOLS, dispatch_tool_call
from ai_training.sandbox.lookup_fixture import FIXTURES

SYS_EN = "You are a helpful bilingual assistant. Call tools only when external lookup or exact arithmetic is needed."
SYS_ID = "Anda adalah asisten dwibahasa yang membantu. Gunakan alat hanya saat perhitungan tepat atau pencarian diperlukan."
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
CTX_EN = ("in backend services", "in distributed systems", "during code reviews", "in CLI utilities", "for software teams")
CTX_ID = ("pada layanan backend", "pada sistem terdistribusi", "saat tinjauan kode", "pada utilitas CLI", "bagi tim rekayasa")


def iter_tool_sft_records(mode: str, *, seed: int = 42, epoch: int = 0) -> Iterator[dict[str, object]]:
    if mode not in ("positive", "negative") or isinstance(seed, bool) or not isinstance(seed, int) or isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Invalid mode, seed, or epoch for iter_tool_sft_records")

    def make_calc(rng: random.Random, kind: int) -> str:
        a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 99)
        return (f"{a} + {b}", f"{a} * {b}", f"({a} + {b}) * {c}", f"({a} * {b}) - {c}")[kind % 4]

    def mk_rec(is_id: bool, user: str, exchanges: list[dict[str, object]], f_think: str, reply: str, rg: str | None = None, r_mode: str = "think") -> dict[str, object]:
        rec: dict[str, object] = {"mode": r_mode, "system": SYS_ID if is_id else SYS_EN, "tools": copy.deepcopy(DEFAULT_TOOLS), "turns": [{"user": user, "tool_exchanges": exchanges, "final_think": f_think, "reply": reply[:140]}]}
        if rg is not None:
            rec["_route_group"] = rg
        return rec

    def build_positive() -> list[dict[str, object]]:
        rng, recs, seen = random.Random(seed ^ 0x51A7), [], set()
        fixtures = [(dom, q) for dom, table in FIXTURES.items() for q in table]
        for idx in range(600):
            expr = make_calc(rng, idx)
            while expr in seen:
                expr = make_calc(rng, rng.randrange(4))
            seen.add(expr)
            c1 = {"id": "c1", "name": "calculator", "arguments": {"expr": expr}}
            o1, is_id = dispatch_tool_call(c1), (idx % 2) == 1
            user = f"Hitung nilai tepat dari {expr}." if is_id else f"Calculate the exact value of {expr}."
            th = "Gunakan alat calculator untuk hasil tepat." if is_id else "Use calculator for an exact arithmetic result."
            reply = f"Hasil perhitungan tepat dari {expr} adalah {o1['result']}." if is_id else f"The exact value of {expr} computed by calculator is {o1['result']}."
            recs.append(mk_rec(is_id, user, [{"think": th, "tool_calls": [c1], "outputs": [o1]}], "Laporkan hasil alat secara ringkas." if is_id else "Report the verified tool result concisely.", reply))
        for idx in range(280):
            dom, q = fixtures[idx % len(fixtures)]
            c1 = {"id": "c1", "name": "lookup_fixture", "arguments": {"domain": dom, "query": q}}
            o1, is_id, var = dispatch_tool_call(c1), (idx % 2) == 1, idx // len(fixtures)
            res = o1["result"]
            if dom == "weather":
                user = f"Cek kondisi cuaca {q} saat ini (catatan #{var + 1})." if is_id else f"Check the current weather conditions for {q} (request #{var + 1})."
                reply = f"Cuaca di {res['city']} saat ini {res['condition']} dengan suhu {res['temp_c']} C." if is_id else f"Current weather in {res['city']} is {res['condition']} at {res['temp_c']} degrees C."
            else:
                user = f"Cari ringkasan dokumentasi tentang {q} (referensi #{var + 1})." if is_id else f"Look up the internal docs summary for {q} (reference #{var + 1})."
                reply = f"Dokumentasi {res['topic']}: {res['summary']}" if is_id else f"Docs for {res['topic']}: {res['summary']}"
            recs.append(mk_rec(is_id, user, [{"think": "Cari data di fixture lokal." if is_id else "Query the offline fixture store.", "tool_calls": [c1], "outputs": [o1]}], "Sampaikan data fixture dengan akurat." if is_id else "Present the fixture lookup accurately.", reply, f"fixture:{dom}:{q}"))
        for idx in range(280):
            dom, q = fixtures[idx % len(fixtures)]
            expr = make_calc(rng, idx)
            c1, c2 = {"id": "c1", "name": "calculator", "arguments": {"expr": expr}}, {"id": "c2", "name": "lookup_fixture", "arguments": {"domain": dom, "query": q}}
            o1, o2, is_id = dispatch_tool_call(c1), dispatch_tool_call(c2), (idx % 2) == 1
            user = f"Hitung {expr} dan cek data {dom} untuk {q} sekaligus." if is_id else f"Compute {expr} and look up {dom} info for {q} together."
            info = f"{o2['result']['temp_c']} C ({o2['result']['condition']})" if dom == "weather" else str(o2["result"]["topic"])
            reply = f"Hasil {expr} adalah {o1['result']}, dan data {q} menunjukkan {info}." if is_id else f"Result for {expr} is {o1['result']}, and lookup for {q} reports {info}."
            recs.append(mk_rec(is_id, user, [{"think": "Panggil kedua alat secara paralel." if is_id else "Invoke both tools in parallel.", "tool_calls": [c1, c2], "outputs": [o1, o2]}], "Gabungkan kedua hasil alat." if is_id else "Combine both verified outputs.", reply, f"fixture:{dom}:{q}"))
        cities = list(FIXTURES["weather"])
        for idx in range(240):
            city, delta = cities[idx % len(cities)], rng.randint(2, 45)
            c1 = {"id": "c1", "name": "lookup_fixture", "arguments": {"domain": "weather", "query": city}}
            o1 = dispatch_tool_call(c1)
            temp_c = int(o1["result"]["temp_c"])
            expr = f"({temp_c} * 9) / 5 + 32" if idx % 2 == 0 else f"{temp_c} + {delta}"
            c2 = {"id": "c2", "name": "calculator", "arguments": {"expr": expr}}
            o2, is_id = dispatch_tool_call(c2), (idx % 3) == 0
            if idx % 2 == 0:
                user = f"Cari suhu {city} lalu konversi ke Fahrenheit (sesi #{idx + 1})." if is_id else f"Find the temperature in {city} and convert it to Fahrenheit (case #{idx + 1})."
                reply = f"Suhu {o1['result']['city']} {temp_c} C setara dengan {o2['result']} F." if is_id else f"{o1['result']['city']} is {temp_c} C, which equals {o2['result']} degrees F."
            else:
                user = f"Cek suhu {city} lalu tambahkan {delta} derajat." if is_id else f"Look up the temperature in {city} and add {delta} degrees."
                reply = f"Suhu {o1['result']['city']} {temp_c} C ditambah {delta} menjadi {o2['result']} C." if is_id else f"{o1['result']['city']} at {temp_c} C plus {delta} degrees equals {o2['result']} C."
            exs = [{"think": "Ambil suhu kota dulu." if is_id else "Look up the city temperature first.", "tool_calls": [c1], "outputs": [o1]}, {"think": "Hitung nilai lanjutan dari suhu." if is_id else "Run follow-up arithmetic on the temperature.", "tool_calls": [c2], "outputs": [o2]}]
            recs.append(mk_rec(is_id, user, exs, "Jawab berdasarkan dua langkah alat." if is_id else "Answer from both chained tool results.", reply, f"fixture:weather:{city}"))
        return recs

    def build_negative() -> list[dict[str, object]]:
        recs: list[dict[str, object]] = []
        for idx, (t_en, t_id, a_en, a_id) in enumerate(CONCEPT_TOPICS):
            for c_i, (ce, ci) in enumerate(zip(CTX_EN, CTX_ID)):
                for f_i, (fe, fi) in enumerate(zip(NEG_FRAMES_EN, NEG_FRAMES_ID)):
                    rm = "think" if (idx + c_i + f_i) % 2 == 0 else "no_think"
                    te = "Conceptual question; answer directly without tools." if rm == "think" else ""
                    ti = "Pertanyaan konseptual; jawab langsung tanpa alat." if rm == "think" else ""
                    recs.append(mk_rec(False, fe.format(t=t_en, c=ce), [], te, a_en, r_mode=rm))
                    recs.append(mk_rec(True, fi.format(t=t_id, c=ci), [], ti, a_id, r_mode=rm))
        return recs

    pool = build_positive() if mode == "positive" else build_negative()
    order = list(range(len(pool)))
    random.Random(seed + epoch * 7919).shuffle(order)
    return (pool[i] for i in order)
