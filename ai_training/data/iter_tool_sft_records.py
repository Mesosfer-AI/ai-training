"""Generate deterministic bilingual positive and negative tool-use SFT records offline."""

from __future__ import annotations
import itertools, json, random
from collections.abc import Iterator
from ai_training.sandbox.dispatch_tool_call import DEFAULT_TOOLS, dispatch_tool_call
from ai_training.sandbox.lookup_fixture import FIXTURES

SYS_DEFAULT, TOOLS_JSON = "You are a helpful assistant.", json.dumps(DEFAULT_TOOLS)
SYS_EN = "You are a helpful bilingual assistant. Call tools only when external lookup or exact arithmetic is needed."
SYS_ID = "Anda adalah asisten dwibahasa yang membantu. Gunakan alat hanya saat perhitungan tepat atau pencarian diperlukan."
DISP = {"jakarta": "Jakarta", "tokyo": "Tokyo", "london": "London", "san francisco": "San Francisco", "fire-ai": "Fire-AI", "muon": "Muon", "swa": "SWA"}
PFX_EN, PFX_ID = ("", "Please ", "Can you ", "Quickly ", "Right now, ", "Before we start, ", "Before the meeting, ", "Hi, ", "For my notes, "), ("", "Tolong ", "Bisakah kamu ", "Mohon ", "Saat ini, ", "Sebelum mulai, ", "Sebelum rapat, ", "Halo, ", "Untuk catatan saya, ")
CALC_EN, CALC_ID = ("Compute {expr}.", "What is {expr}?", "Compute {expr} using the calculator tool.", "Calculate the exact value of {expr}."), ("Hitung {expr}.", "Berapa hasil {expr}?", "Hitung nilai tepat dari {expr}.", "Hitung {expr} memakai alat calculator.")
W_EN, D_EN = ("Retrieve current weather conditions for {q} with lookup_fixture.", "Check the current weather conditions for {q}.", "Use lookup_fixture to check weather conditions for {q}.", "Look up current weather in {q}."), ("Fetch internal documentation for {q} with lookup_fixture.", "Look up the internal docs summary for {q}.", "Check internal docs for {q} with lookup_fixture.", "Find documentation about {q}.")
W_ID, D_ID = ("Periksa cuaca {q} memakai alat lookup_fixture.", "Cek kondisi cuaca {q} saat ini.", "Gunakan lookup_fixture untuk mengecek cuaca di {q}.", "Cari info cuaca terbaru untuk {q}."), ("Cari dokumentasi {q} memakai alat lookup_fixture.", "Cari ringkasan dokumentasi tentang {q}.", "Periksa dokumentasi internal {q} dengan lookup_fixture.", "Temukan info dokumentasi untuk {q}.")
P_EN, P_ID = ("Compute {expr} and look up {dom} info for {q} together.", "Use calculator for {expr} and lookup_fixture for {dom} data on {q}.", "Calculate {expr} and check {dom} details for {q} with lookup_fixture.", "Evaluate {expr} alongside a {dom} lookup for {q}."), ("Hitung {expr} dan cek data {dom} untuk {q} sekaligus.", "Gunakan calculator untuk {expr} dan lookup_fixture untuk data {dom} {q}.", "Hitung {expr} serta periksa info {dom} {q} memakai lookup_fixture.", "Cari hasil {expr} bersama pencarian {dom} untuk {q}.")
F_EN, F_ID = ("Find the temperature in {q} and convert it to Fahrenheit.", "Use lookup_fixture to get the temperature in {q}, then convert it to Fahrenheit.", "Check {q} weather with lookup_fixture and compute the Fahrenheit temperature."), ("Cari suhu {q} lalu konversi ke Fahrenheit.", "Gunakan lookup_fixture untuk cek suhu {q}, lalu ubah ke Fahrenheit.", "Periksa cuaca {q} dengan lookup_fixture dan hitung suhunya dalam Fahrenheit.")
A_EN, A_ID = ("Look up the temperature in {q} and add {d} degrees.", "Use lookup_fixture to get the temperature in {q}, then add {d} degrees.", "Check {q} temperature with lookup_fixture and compute the total plus {d} degrees."), ("Cek suhu {q} lalu tambahkan {d} derajat.", "Gunakan lookup_fixture untuk mengambil suhu {q}, lalu tambahkan {d} derajat.", "Periksa suhu {q} dengan lookup_fixture dan hitung hasilnya ditambah {d} derajat.")
CONCEPT_TOPICS: tuple[tuple[str, str, str, str], ...] = (("hash tables", "tabel hash", "Hash tables map keys to buckets via a hash function for average O(1) lookup.", "Tabel hash memetakan kunci ke bucket lewat fungsi hash agar pencarian rata-rata O(1)."), ("binary search", "pencarian biner", "Binary search halves a sorted array each step to locate a target in O(log n) time.", "Pencarian biner membagi dua larik terurut di tiap langkah untuk mencari target dalam O(log n)."),
    ("garbage collection", "pengumpulan sampah memori", "Garbage collection automatically reclaims unreachable heap objects to prevent memory leaks.", "Pengumpulan sampah memori membebaskan objek heap yang tidak lagi terjangkau agar memori aman."), ("idempotent HTTP methods", "metode HTTP idempoten", "An idempotent HTTP method like PUT or DELETE produces the same server state if repeated.", "Metode HTTP idempoten seperti PUT atau DELETE memberi status server sama meski diulang."),
    ("database indexing", "indeks basis data", "A B-tree index speeds up range and equality queries at the cost of extra write overhead.", "Indeks B-tree mempercepat kueri rentang dan kesamaan dengan tambahan biaya saat penulisan."), ("TCP handshakes", "jabat tangan TCP", "TCP establishes reliable connections via a three-way SYN, SYN-ACK, and ACK handshake.", "TCP membangun koneksi andal melalui jabat tangan tiga arah SYN, SYN-ACK, dan ACK."),
    ("recursion and base cases", "rekursi dan kasus dasar", "Every recursive function requires a reachable base case so the call stack terminates safely.", "Setiap fungsi rekursif membutuhkan kasus dasar agar tumpukan panggilan berhenti dengan aman."), ("immutable data structures", "struktur data tak berubah", "Immutable structures avoid unintended aliasing mutations and simplify concurrent state sharing.", "Struktur tak berubah mencegah mutasi tak terduga dan menyederhanakan berbagi status paralel."),
    ("unit test isolation", "isolasi pengujian unit", "Isolated unit tests avoid shared mutable state so failures pinpoint one deterministic defect.", "Pengujian unit terisolasi menghindari status bersama agar kegagalan menunjuk satu bug pasti."), ("UTF-8 character encoding", "pengodean karakter UTF-8", "UTF-8 encodes Unicode code points in one to four bytes while preserving full ASCII compatibility.", "UTF-8 mengodekan karakter Unicode dalam satu hingga empat byte sambil tetap kompatibel ASCII."),
    ("deadlock prevention", "pencegahan deadlock", "Acquiring locks in a strict global order prevents circular wait conditions and deadlocks.", "Mengambil kunci dalam urutan global yang ketat mencegah tunggu melingkar dan deadlock."), ("LRU cache eviction", "kebijakan eviksi cache LRU", "Least Recently Used eviction removes the stalest entry when a bounded cache reaches capacity.", "Eviksi LRU menghapus entri paling lama tidak dipakai saat kapasitas cache penuh."))
NEG_FRAMES_EN, NEG_FRAMES_ID = ("Explain {t} {c}.", "What is the purpose of {t} {c}?", "Summarize how {t} works {c}.", "Why do engineers use {t} {c}?", "Give a concise overview of {t} {c}.", "Describe the main trade-off of {t} {c}.", "How would you teach {t} {c}?", "State the core principle of {t} {c}."), ("Jelaskan {t} {c}.", "Apa manfaat utama {t} {c}?", "Ringkas cara kerja {t} {c}.", "Mengapa tim memakai {t} {c}?", "Berikan gambaran singkat {t} {c}.", "Uraikan prinsip dasar {t} {c}.", "Bagaimana mengenalkan {t} {c}?", "Sebutkan tujuan inti {t} {c}.")
CTX_EN, CTX_ID = ("in backend services", "in distributed systems", "during code reviews", "in CLI utilities", "for software teams"), ("pada layanan backend", "pada sistem terdistribusi", "saat tinjauan kode", "pada utilitas CLI", "bagi tim rekayasa")
GR_BASE = (("Hello!", "Halo!", "Hello! I am glad to help you today. What topic or question would you like to explore?", "Halo! Saya senang membantu Anda hari ini. Topik atau pertanyaan apa yang ingin Anda bahas?"), ("Hi there!", "Hai di sana!", "Hi there! Let me know what you are working on and I will be happy to assist.", "Hai! Beri tahu apa yang sedang Anda kerjakan dan saya siap membantu dengan senang hati."),
    ("Good morning!", "Selamat pagi!", "Good morning! Wishing you a productive day ahead. How can I help you get started?", "Selamat pagi! Semoga hari Anda produktif. Ada hal apa yang bisa saya bantu hari ini?"), ("Good afternoon!", "Selamat siang!", "Good afternoon! Hope your day is going smoothly. What can we work through together?", "Selamat siang! Semoga hari Anda berjalan lancar. Apa yang bisa kita kerjakan bersama?"),
    ("Good evening!", "Selamat malam!", "Good evening! I am here whenever you want to brainstorm, write, or ask a question.", "Selamat malam! Saya siap membantu kapan pun Anda ingin berdiskusi, menulis, atau bertanya."), ("Hey, quick hello!", "Hei, salam hangat!", "Hello! Thanks for saying hi. Whenever you need assistance with anything, just ask.", "Halo! Terima kasih sudah menyapa. Kapan saja Anda butuh bantuan, silakan langsung tanya."),
    ("Nice to meet you!", "Senang berkenalan denganmu!", "Nice to meet you too! Feel free to share any question, draft, or idea you have.", "Senang berkenalan denganmu juga! Silakan bagikan pertanyaan, draf, atau ide yang Anda punya."), ("Greetings!", "Salam kenal!", "Greetings! I am ready to help with questions, writing, planning, or everyday advice.", "Salam kenal! Saya siap membantu untuk pertanyaan, penulisan, perencanaan, atau saran harian."))
GR_SFX = (("", ""), (" How are you today?", " Apa kabar hari ini?"), (" Ready to chat for a minute?", " Siap mengobrol sebentar?"), (" What kinds of tasks can we work on?", " Hal apa saja yang bisa kita kerjakan bersama?"), (" Thanks for being here to help.", " Terima kasih sudah siap membantu."))
LIFE_TOPICS = (("staying hydrated", "menjaga hidrasi tubuh", "Keep a water bottle within reach and take steady sips across the day instead of waiting until you feel thirsty.", "Simpan botol minum di dekat Anda dan minum sedikit demi sedikit sepanjang hari tanpa menunggu merasa haus."), ("maintaining deep focus", "menjaga fokus kerja", "Silence non-urgent notifications, pick one clear task at a time, and work in short uninterrupted blocks.", "Matikan notifikasi yang tidak mendesak, pilih satu tugas utama, lalu kerjakan dalam sesi singkat tanpa gangguan."),
    ("taking restorative breaks", "mengambil jeda istirahat", "Step away from your screen briefly, stretch your shoulders, and rest your eyes so your energy recovers naturally.", "Menjauh sejenak dari layar, regangkan bahu, dan istirahatkan mata agar energi dan konsentrasi pulih kembali."), ("active reading habits", "kebiasaan membaca aktif", "Pause after each section to summarize the main point in your own words, which improves comprehension and recall.", "Berhenti sejenak tiap akhir bagian untuk merangkum gagasan inti dengan kata sendiri agar pemahaman lebih kuat."),
    ("clear concise writing", "menulis secara ringkas dan jelas", "Lead with your main conclusion, use short direct sentences, and trim filler words during a quick final edit.", "Awali dengan kesimpulan utama, gunakan kalimat singkat yang lugas, lalu pangkas kata pengisi saat menyunting."), ("clear team communication", "komunikasi tim yang jelas", "State context, concrete expectations, and next steps plainly so everyone leaves the conversation aligned.", "Sampaikan konteks, harapan yang jelas, dan langkah berikutnya secara lugas agar semua pihak sepaham."),
    ("unwinding before sleep", "menenangkan diri sebelum tidur", "Dim bright screens before bed, jot down tomorrow's top priorities, and follow a calm, predictable evening routine.", "Kurangi cahaya layar sebelum tidur, catat prioritas esok hari, dan jalani rutinitas malam yang tenang."), ("organized note taking", "mencatat secara terstruktur", "Group notes by key takeaways and open questions so you can review decisions quickly without rereading pages.", "Kelompokkan catatan berdasarkan poin utama dan pertanyaan terbuka agar mudah ditinjau ulang kapan saja."),
    ("attentive listening", "mendengarkan secara saksama", "Let the speaker finish their thought, paraphrase what you heard, and ask one clarifying question before replying.", "Biarkan lawan bicara menyelesaikan gagasannya, ulangi inti pesannya, lalu ajukan satu pertanyaan klarifikasi."), ("setting daily priorities", "menentukan prioritas harian", "Choose three high-impact tasks each morning and complete the hardest one before opening routine messages.", "Pilih tiga tugas paling berdampak setiap pagi dan selesaikan yang tersulit sebelum membuka pesan rutin."),
    ("giving helpful feedback", "memberikan masukan yang membangun", "Focus on observable actions rather than personal traits, highlight what worked well, and suggest one clear tweak.", "Fokus pada tindakan nyata bukan pribadi, apresiasi hal yang sudah baik, lalu tawarkan satu saran perbaikan."), ("generating fresh ideas", "menggali ide baru", "List raw ideas freely without judging them first, then cluster and refine the strongest options afterward.", "Tulis semua ide mentah tanpa langsung menilai, lalu kelompokkan dan matangkan pilihan yang paling kuat."))
LIFE_FRAMES_EN, LIFE_FRAMES_ID = ("Give me a practical tip on {t} {c}.", "How can I build a better habit for {t} {c}?", "Share one simple idea about {t} {c}.", "What is a helpful approach to {t} {c}?", "Offer brief advice on {t} {c}.", "Suggest a steady way to practice {t} {c}."), ("Berikan kiat praktis untuk {t} {c}.", "Bagaimana membangun kebiasaan baik dalam {t} {c}?", "Bagikan satu ide sederhana tentang {t} {c}.", "Apa pendekatan yang membantu untuk {t} {c}?", "Berikan saran singkat mengenai {t} {c}.", "Sarankan cara rutin untuk melatih {t} {c}.")
LIFE_CTX_EN, LIFE_CTX_ID = ("at work", "during busy weekdays", "when studying at home", "before a big deadline", "in daily life"), ("saat bekerja", "pada hari kerja yang padat", "saat belajar di rumah", "menjelang tenggat penting", "dalam rutinitas harian")

def iter_tool_sft_records(mode: str, *, seed: int = 42, epoch: int = 0) -> Iterator[dict[str, object]]:
    if mode not in ("positive", "negative") or isinstance(seed, bool) or not isinstance(seed, int) or isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Invalid mode, seed, or epoch for iter_tool_sft_records")
    def next_calc(rng: random.Random, seen: set[str], kind: int) -> tuple[str, int]:
        while True:
            a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 99)
            expr, val = ((f"{a} + {b}", a + b), (f"{a} * {b}", a * b), (f"({a} + {b}) * {c}", (a + b) * c), (f"({a} * {b}) - {c}", (a * b) - c))[kind % 4]
            if expr not in seen:
                seen.add(expr)
                return expr, val
            kind = rng.randrange(4)
    def add_pfx(pfx: str, body: str) -> str:
        out = (pfx + body[0].lower() + body[1:]) if pfx else body
        return (out[:-1] + "?") if pfx.startswith(("Can ", "Bisakah ")) and out.endswith(".") else out
    def mk_rec(is_id: bool, user: str, exchanges: list[dict[str, object]], f_think: str, reply: str, rg: str | None = None, r_mode: str = "think", sys_idx: int = 0) -> dict[str, object]:
        exs, ft = ([{**ex, "think": ""} for ex in exchanges] if r_mode == "no_think" else exchanges), ("" if r_mode == "no_think" else f_think)
        sys_p = (SYS_ID if is_id else SYS_EN) if sys_idx % 4 == 0 else SYS_DEFAULT
        rec: dict[str, object] = {"mode": r_mode, "system": sys_p, "tools": json.loads(TOOLS_JSON), "turns": [{"user": user, "tool_exchanges": exs, "final_think": ft, "reply": reply[:140]}]}
        return {**rec, "_route_group": rg} if rg is not None else rec
    def build_positive() -> list[dict[str, object]]:
        rng, recs, seen = random.Random((seed ^ 0x51A7) + epoch * 104729), [], set()
        fixtures, cities = [(dom, q) for dom, table in FIXTURES.items() for q in table], list(FIXTURES["weather"])
        fix_res = {(d, q): dispatch_tool_call({"id": "c1", "name": "lookup_fixture", "arguments": {"domain": d, "query": DISP[q]}})["result"] for d, q in fixtures}
        for idx in range(2192):
            expr, val = next_calc(rng, seen, (idx // 4) + idx)
            c1, o1 = {"id": "c1", "name": "calculator", "arguments": {"expr": expr}}, {"id": "c1", "name": "calculator", "status": "ok", "result": val}
            is_id, rm = (idx % 2) == 1, ("think" if (idx // 2) % 2 == 0 else "no_think")
            user = (CALC_ID if is_id else CALC_EN)[(idx // 4) % 4].format(expr=expr)
            reply = f"Hasil perhitungan tepat dari {expr} adalah {val}." if is_id else f"The exact value of {expr} computed by calculator is {val}."
            recs.append(mk_rec(is_id, user, [{"think": "Gunakan alat calculator untuk hasil tepat." if is_id else "Use calculator for an exact arithmetic result.", "tool_calls": [c1], "outputs": [o1]}], "Laporkan hasil alat secara ringkas." if is_id else "Report the verified tool result concisely.", reply, f"calc:{is_id}:{expr}", rm, (idx // 4) + idx))
        for idx in range(1008):
            (dom, q), var = fixtures[idx % 7], idx // 7
            grp, is_id, rm, res = var // 4, (var % 2) == 1, ("think" if (var // 2) % 2 == 0 else "no_think"), dict(fix_res[(dom, q)])
            p_i, t_i, q_surf = grp // 4, grp % 4, (DISP[q] if ((grp // 4) + (grp % 4)) % 2 == 0 else q)
            c1, o1 = {"id": "c1", "name": "lookup_fixture", "arguments": {"domain": dom, "query": q_surf}}, {"id": "c1", "name": "lookup_fixture", "status": "ok", "result": res}
            user = add_pfx((PFX_ID if is_id else PFX_EN)[p_i], ((W_ID if is_id else W_EN) if dom == "weather" else (D_ID if is_id else D_EN))[t_i].format(q=q_surf))
            reply = (f"Cuaca di {res['city']} saat ini {res['condition']} dengan suhu {res['temp_c']} C." if is_id else f"Current weather in {res['city']} is {res['condition']} at {res['temp_c']} degrees C.") if dom == "weather" else (f"Dokumentasi {res['topic']}: {res['summary']}" if is_id else f"Docs for {res['topic']}: {res['summary']}")
            recs.append(mk_rec(is_id, user, [{"think": "Cari data di fixture lokal." if is_id else "Query the offline fixture store.", "tool_calls": [c1], "outputs": [o1]}], "Sampaikan data fixture dengan akurat." if is_id else "Present the fixture lookup accurately.", reply, f"fix1:{dom}:{q}:{grp}", rm, grp + var))
        for idx in range(1000):
            (dom, q), (expr, val) = fixtures[idx % 7], next_calc(rng, seen, (idx // 4) + idx)
            is_id, rm, q_surf, res = (idx % 2) == 1, ("think" if (idx // 2) % 2 == 0 else "no_think"), (DISP[q] if (idx // 7) % 2 == 0 else q), dict(fix_res[(dom, q)])
            c1, c2 = {"id": "c1", "name": "calculator", "arguments": {"expr": expr}}, {"id": "c2", "name": "lookup_fixture", "arguments": {"domain": dom, "query": q_surf}}
            o1, o2 = {"id": "c1", "name": "calculator", "status": "ok", "result": val}, {"id": "c2", "name": "lookup_fixture", "status": "ok", "result": res}
            user = add_pfx((PFX_ID if is_id else PFX_EN)[(idx // 16) % len(PFX_EN)], (P_ID if is_id else P_EN)[(idx // 4) % 4].format(expr=expr, dom=dom, q=q_surf))
            info = f"{res['temp_c']} C ({res['condition']})" if dom == "weather" else str(res["topic"])
            reply = f"Hasil {expr} adalah {val}, dan data {q_surf} menunjukkan {info}." if is_id else f"Result for {expr} is {val}, and lookup for {q_surf} reports {info}."
            recs.append(mk_rec(is_id, user, [{"think": "Panggil kedua alat secara paralel." if is_id else "Invoke both tools in parallel.", "tool_calls": [c1, c2], "outputs": [o1, o2]}], "Gabungkan kedua hasil alat." if is_id else "Combine both verified outputs.", reply, f"fix2:{dom}:{q}:{idx // 4}", rm, (idx // 4) + idx))
        for idx in range(800):
            grp, is_f, is_id, rm = idx // 8, (idx % 2) == 0, ((idx // 2) % 2) == 1, ("think" if (idx // 4) % 2 == 0 else "no_think")
            city, city_b, delta = cities[grp % 4], grp // 4, rng.randint(2, 45)
            q_surf, res, p_i, t_i = (DISP[city] if (city_b + (grp % 4)) % 2 == 0 else city), dict(fix_res[("weather", city)]), city_b % 9, city_b // 9
            temp_c = int(res["temp_c"])
            expr, val = (f"({temp_c} * 9) / 5 + 32", (temp_c * 9) / 5 + 32) if is_f else (f"{temp_c} + {delta}", temp_c + delta)
            c1, o1 = {"id": "c1", "name": "lookup_fixture", "arguments": {"domain": "weather", "query": q_surf}}, {"id": "c1", "name": "lookup_fixture", "status": "ok", "result": res}
            c2, o2 = {"id": "c2", "name": "calculator", "arguments": {"expr": expr}}, {"id": "c2", "name": "calculator", "status": "ok", "result": val}
            user = add_pfx((PFX_ID if is_id else PFX_EN)[p_i], (F_ID if is_id else F_EN)[t_i].format(q=q_surf) if is_f else (A_ID if is_id else A_EN)[t_i].format(q=q_surf, d=delta))
            reply = (f"Suhu {res['city']} {temp_c} C setara dengan {val} F." if is_id else f"{res['city']} is {temp_c} C, which equals {val} degrees F.") if is_f else (f"Suhu {res['city']} {temp_c} C ditambah {delta} menjadi {val} C." if is_id else f"{res['city']} at {temp_c} C plus {delta} degrees equals {val} C.")
            exs = [{"think": "Ambil suhu kota dulu." if is_id else "Look up the city temperature first.", "tool_calls": [c1], "outputs": [o1]}, {"think": "Hitung nilai lanjutan dari suhu." if is_id else "Run follow-up arithmetic on the temperature.", "tool_calls": [c2], "outputs": [o2]}]
            recs.append(mk_rec(is_id, user, exs, "Jawab berdasarkan dua langkah alat." if is_id else "Answer from both chained tool results.", reply, f"fix3:{city}:{grp}", rm, (idx // 32) + (idx // 8) + idx))
        return recs
    def build_negative() -> list[dict[str, object]]:
        recs: list[dict[str, object]] = []
        for (idx, (t_en, t_id, a_en, a_id)), (c_i, (ce, ci)), (f_i, (fe, fi)) in itertools.product(enumerate(CONCEPT_TOPICS), enumerate(zip(CTX_EN, CTX_ID)), enumerate(zip(NEG_FRAMES_EN, NEG_FRAMES_ID))):
            rm, rg, k = ("think" if (idx + c_i + f_i) % 2 == 0 else "no_think"), f"neg:c:{idx}:{c_i}:{f_i}", len(recs)
            recs.append(mk_rec(False, fe.format(t=t_en, c=ce), [], "Conceptual question; answer directly without tools.", a_en, rg, rm, (k // 4) + k))
            recs.append(mk_rec(True, fi.format(t=t_id, c=ci), [], "Pertanyaan konseptual; jawab langsung tanpa alat.", a_id, rg, rm, ((k + 1) // 4) + k + 1))
        casual = [(f"{ge}{se}", f"{gi}{si}", re_, ri) for (ge, gi, re_, ri), (se, si) in itertools.product(GR_BASE, GR_SFX)] + [(fe.format(t=te, c=ce), fi.format(t=ti, c=ci), ae, ai) for (te, ti, ae, ai), (ce, ci), (fe, fi) in itertools.product(LIFE_TOPICS, zip(LIFE_CTX_EN, LIFE_CTX_ID), zip(LIFE_FRAMES_EN, LIFE_FRAMES_ID))]
        for g_idx, (u_en, u_id, r_en, r_id) in enumerate(casual):
            rg, k = f"neg:g:{g_idx}", len(recs)
            for j, (is_id, u, r, rm) in enumerate(((False, u_en, r_en, "think"), (True, u_id, r_id, "think"), (False, u_en, r_en, "no_think"), (True, u_id, r_id, "no_think"))):
                recs.append(mk_rec(is_id, u, [], "Permintaan umum; jawab langsung tanpa alat." if is_id else "Everyday request; reply directly without tools.", r, rg, rm, ((k + j) // 4) + k + j))
        return recs
    pool = build_positive() if mode == "positive" else build_negative()
    order = list(range(len(pool)))
    random.Random(seed + epoch * 7919).shuffle(order)
    return (pool[i] for i in order)
