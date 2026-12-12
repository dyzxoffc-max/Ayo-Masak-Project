"""Asisten Dapur: rekomendasi menu dari bahan di kulkas (TF-IDF + KNN) + Cari Resep + Kreasi Ekstrem.
Versi Hugging Face Spaces: data dibaca dari folder data/."""

import os, io, re, glob, html, zipfile, difflib, collections
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import gradio as gr

pd.set_option("display.max_colwidth", 80)

# folder data boleh bernama "data" atau "Data" (Linux membedakan huruf besar/kecil)
DATA_DIR = next((d for d in ("data", "Data", "DATA") if os.path.isdir(d)), "data")
resep = pd.read_csv(os.path.join(DATA_DIR, "resep_kulkas_bicara.csv"))
info = pd.read_csv(os.path.join(DATA_DIR, "menu_info.csv"))
korpus = pd.read_csv(os.path.join(DATA_DIR, "korpus_resep.csv.gz"))

"""Pembersih & penyeragam nama bahan untuk Kulkas Bicara.

Dipakai dua kali dengan aturan yang sama:
1) saat menyiapkan dataset (teks bahan Cookpad yang 'kotor'), dan
2) saat membaca input pengguna di aplikasi.
"""
import re

# Takaran, satuan, dan kata keterangan yang dibuang
UNITS = r"""kg|kilo|gram|gr|grm|g|ons|ml|liter|lt|ltr|l|sdm|sdt|sdk|sendok\s*makan|sendok\s*teh|sendok|
sachet|sachets|saset|bks|bungkus|bh|buah|biji|butir|btr|btg|batang|lembar|lbr|lmbr|helai|ruas|ruas\s*jari|jari|
siung|siong|ikat|ikt|genggam|genggaman|potong|ptg|pcs|pc|piring|mangkok|mangkuk|gelas|cup|cangkir|ekor|
papan|kotak|kaleng|botol|keping|lonjor|blok|iris|irisan|ruang|tangkai|pucuk|batok|cm|centi|sejumput|jumput|
secukupnya|scukupnya|sckpnya|sckp|secukup|sesuai\s*selera|selera|bila\s*suka|jika\s*suka|kalau\s*suka|optional|opsional|
kecil|besar|sedang|ukuran|uk|agak|sedikit|banyak|setengah|seperempat|stgh|sdkt|"""
UNIT_RE = re.compile(r"\b(?:" + re.sub(r"\s+", "", UNITS).strip("|") + r")\b")

PREP = r"""haluskan|dihaluskan|halus|iris|diiris|iris\s*tipis|tipis|cincang|dicincang|geprek|digeprek|memarkan|dimemarkan|
potong|dipotong|potong\s*potong|kotak\s*kotak|bulat|serong|rajang|dirajang|parut|diparut|sangrai|disangrai|goreng|digoreng|
rebus|direbus|kukus|dikukus|bakar|dibakar|tumbuk|ditumbuk|ulek|diulek|sobek|disobek|suwir|disuwir|kupas|dikupas|cuci|bersih|
bersihkan|dibersihkan|buang|dibuang|tiriskan|seduh|larutkan|dilarutkan|cairkan|lumuri|dilumuri|untuk|utk|tuk|buat|bumbu|
dan|atau|yg|yang|aja|saja|pakai|pake|sy|saya|ku|dg|dengan|di|ke|dari|lalu|segar|fresh|matang|mentah|muda|tua|sisa|bagian|
utuh|tanpa|kulit|biji|tulang|instan|instant|merk|merek|sesuai|ala|campur|campuran|aneka|jenis|lain|lainnya|olesan|taburan|
pelengkap|bahan|halusnya|perendam|marinasi|celup|pencelup|"""
PREP_RE = re.compile(r"\b(?:" + re.sub(r"\s+", "", PREP).strip("|") + r")\b")

# Kamus bahan baku: nama baku -> pola (dicek berurutan, yang lebih spesifik dulu)
CANON = [
    # protein
    ("ati ampela", r"\b(ati|hati)\b.*\b(ampela|rempela)\b|\bampela\b|\brempela\b"),
    ("hati sapi", r"\b(ati|hati)\s+(sapi|kambing)\b"),
    ("ati ayam", r"\b(ati|hati)\s*ayam\b"),
    ("ceker ayam", r"\bceker\b"),
    ("ayam", r"\bayam\b(?!\s*(bubuk|kaldu))|\bdada\s*(ayam|fillet)\b|\bpaha\s*(ayam|atas|bawah)?\b|\bfillet\b|\bfilet\b|\bsayap\b|\bchicken\b"),
    ("daging kambing", r"\bkambing\b|\bdomba\b|\bmutton\b|\blamb\b"),
    ("iga sapi", r"\biga\b|\bbuntut\b"),
    ("daging sapi cincang", r"\b(daging|sapi)\b.*\b(giling|cincang)\b|\bgiling\b.*\b(daging|sapi)\b|\bdaging\s*giling\b"),
    ("daging sapi", r"\bdaging\b|\bsapi\b(?!.*\bkaldu\b)|\bsandung\s*lamur\b|\bhas\s*(dalam|luar)\b|\bsengkel\b|\bbeef\b|\btetelan\b|\bkikil\b|\bbabat\b|\bparu\b|\bgajih\b|\blemak\b"),
    ("bakso", r"\bbakso\b|\bpentol\b|\bmeatball\b"),
    ("sosis", r"\bsosis\b|\bsausage\b"),
    ("kornet", r"\bkornet\b|\bcorned\b"),
    ("udang", r"\budang\b|\bshrimp\b|\bprawn\b|\bebi\b"),
    ("cumi", r"\bcumi\b|\bsotong\b"),
    ("ikan teri", r"\b(ikan\s+)?teri(\s+(nasi|medan|jengki|kering|tawar))?\b"),
    ("ikan tongkol", r"\b(ikan\s+)?(tongkol|cakalang|tuna)\b"),
    ("ikan sarden kaleng", r"\b(ikan\s+)?(sarden|sardin)(\s+kaleng)?\b"),
    ("ikan asin", r"\bikan\s*asin\b|\bjambal\b|\bpeda\b"),
    ("ikan", r"\bikan\b|\bnila\b|\bmujair\b|\bkembung\b|\bkakap\b|\bgurame\b|\bgurami\b|\bbawal\b|\bpatin\b|\blele\b|\btenggiri\b|\bbandeng\b|\bsalmon\b|\bdori\b|\bpindang\b|\bbaronang\b|\bkerapu\b|\bmas\b"),
    ("telur asin", r"\btelur\s*asin\b|\btelor\s*asin\b"),
    ("telur", r"\bpuyuh\b|\btelur\b|\btelor\b|\begg\b"),
    ("tahu", r"\btahu\b|\btofu\b"),
    ("tempe", r"\btempe\b|\btempeh\b"),
    ("oncom", r"\boncom\b"),
    ("keju", r"\bkeju\b|\bcheese\b|\bmozarella\b|\bmozzarella\b|\bcheddar\b"),
    ("susu", r"\bsusu\b|\bmilk\b|\bkrimer\b|\bcreamer\b|\bevaporasi\b|\bkental\s*manis\b"),
    # karbohidrat
    ("nasi", r"\bnasi\b"),
    ("beras", r"\bberas\b(?!.*tepung)"),
    ("mie", r"\bmie\b|\bmi\b|\bmee\b|\bnoodle\b|\bbihun\b|\bkwetiau\b|\bmiso\b"),
    ("soun", r"\bsoun\b|\bsohun\b"),
    ("kentang", r"\bkentang\b|\bpotato\b"),
    ("roti", r"\broti\b|\bbread\b|\bpanir\b"),
    ("kulit lumpia", r"\blumpia\b|\bpangsit\b|\bkulit\s*martabak\b|\bspring\s*roll\b"),
    ("tepung panir", r"\bpanir\b|\bpanko\b|\bbread\s*crumb"),
    ("tepung bumbu", r"\btepung\s*bumbu\b|\bsajiku\b|\bkobe\b|\bcrispy\b"),
    ("tepung maizena", r"\bmaizena\b|\bmaezena\b|\bmaizenna\b|\btepung\s*jagung\b|\bcorn\s*starch\b|\bcornstarch\b"),
    ("tepung beras", r"\btepung\s*beras\b|\brose\s*brand\b"),
    ("tepung tapioka", r"\btapioka\b|\bkanji\b|\bsagu\b|\baci\b"),
    ("tepung terigu", r"\bterigu\b|\btepung\b|\bsegitiga\b|\bflour\b"),
    # sayur & buah
    ("kangkung", r"\bkangkung\b"),
    ("bayam", r"\bbayam\b"),
    ("sawi", r"\bsawi\b|\bcaisim\b|\bpakcoy\b|\bpak\s*coy\b|\bbok\s*choy\b|\bpokcoy\b"),
    ("kol", r"\bkol\b(?!\s*bunga)|\bkubis\b|\bkobis\b|\bcabbage\b"),
    ("kembang kol", r"\bkembang\s*kol\b|\bbunga\s*kol\b|\bkol\s*bunga\b"),
    ("brokoli", r"\bbrokoli\b|\bbrocoli\b|\bbroccoli\b"),
    ("wortel", r"\bwortel\b|\bwortol\b|\bcarrot\b"),
    ("buncis", r"\bbuncis\b"),
    ("kacang panjang", r"\bkacang\s*panjang\b"),
    ("kacang tanah", r"\bkacang\s*tanah\b|\bkacang\b(?!\s*(panjang|polong|kedelai|merah|hijau|mete))"),
    ("tauge", r"\btauge\b|\btoge\b|\btaoge\b|\bkecambah\b"),
    ("terong", r"\bterong\b|\bterung\b"),
    ("labu siam", r"\blabu\s*siam\b|\bjipang\b|\bwaluh\b"),
    ("jagung", r"\bjagung\b(?!.*tepung)|\bcorn\b"),
    ("jamur", r"\bjamur\b|\bmushroom\b"),
    ("pete", r"\bpete\b|\bpetai\b"),
    ("tomat", r"\btomat\b|\btomato\b"),
    ("timun", r"\btimun\b|\bmentimun\b|\bketimun\b"),
    ("nanas", r"\bnanas\b|\bnenas\b"),
    ("paprika", r"\bpaprika\b|\bbell\s*pepper\b"),
    ("kacang polong", r"\bkacang\s*polong\b|\bpolong\b|\bbuncis\s*kapri\b"),
    ("daun singkong", r"\bdaun\s*singkong\b|\bdaun\s*ubi\b"),
    ("pisang", r"\bpisang\b(?!\s*daun)"),
    ("pare", r"\bpare\b|\bpria\b"),
    ("daun pepaya", r"\bpepaya\b"),
    # bumbu segar
    ("bawang bombay", r"\bbombay\b|\bbombai\b|\bonion\b"),
    ("bawang goreng", r"\bbawang\s*goreng\b|\bbawang\s*merah\s*goreng\b"),
    ("bawang putih", r"\bbawang\s*putih\b|\bbawah\s*putih\b|\bbaput\b|\bbawput\b|\bgarlic\b|\bbwg\s*putih\b|\bbw\s*putih\b"),
    ("bawang merah", r"\bbawang\s*merah\b|\bbawah\s*merah\b|\bbamer\b|\bbawmer\b|\bbrambang\b|\bshallot\b|\bbwg\s*merah\b|\bbw\s*merah\b"),
    ("daun bawang", r"\bbawang\s*(daun|prei|pre|perei)\b|\bdaun\s*(pre|prei)\b|\bdaun\s*bawang\b|\bdaun\s*bwg\b|\bloncang\b|\bspring\s*onion\b"),
    ("seledri", r"\bseledri\b|\bsledri\b|\bseledry\b|\bceleri\b|\bcelery\b"),
    ("cabai rawit", r"\b(cabai|cabe|cabay|lombok|lombo|chili|chilli)\s*rawit\b|\brawit\b|\bcengek\b|\bcengis\b"),
    ("cabai hijau", r"\b(cabai|cabe|lombok)\s*(hijau|ijo|ijau)\b"),
    ("cabai bubuk", r"\b(cabai|cabe)\s*bubuk\b|\bbubuk\s*(cabai|cabe)\b|\bchili\s*powder\b|\bboncabe\b|\bbon\s*cabe\b"),
    ("cabai kering", r"\b(cabai|cabe)\s*kering\b"),
    ("cabai merah", r"\bcabai\b|\bcabe\b|\bcabay\b|\blombok\b|\bchili\b|\bchilli\b|\bkeriting\b"),
    ("jahe", r"\bjahe\b|\bginger\b"),
    ("kunyit", r"\bkunyit\b|\bkunir\b|\bturmeric\b"),
    ("lengkuas", r"\blengkuas\b|\blengkoas\b|\blaos\b|\blaos\b|\bgalangal\b"),
    ("kencur", r"\bkencur\b"),
    ("temu kunci", r"\btemu\s*kunci\b"),
    ("serai", r"\bserai\b|\bserei\b|\bsereh\b|\bsere\b|\blemongrass\b"),
    ("daun salam", r"\bsalam\b"),
    ("daun jeruk", r"\bdaun\s*jeruk\b|\bdaun\s*jeru\b"),
    ("daun kemangi", r"\bkemangi\b|\bbasil\b"),
    ("daun pandan", r"\bpandan\b"),
    ("daun pisang", r"\bdaun\s*pisang\b"),
    ("jeruk nipis", r"\bjeruk\s*(nipis|limau|lemon|purut)\b|\blemon\b|\blime\b|\bnipis\b|\bjeruk\b"),
    ("asam jawa", r"\basam\s*jawa\b|\basem\s*jawa\b|\basam\s*kandis\b|\bblimbing\s*wuluh\b|\basam\b|\basem\b"),
    # bumbu kering & saus
    ("kemiri", r"\bkemiri\b|\bmiri\b|\bmuncang\b"),
    ("ketumbar", r"\bketumbar\b|\btumbar\b|\bcoriander\b|\bmketumbar\b"),
    ("jintan", r"\bjinten\b|\bjintan\b|\bcumin\b"),
    ("pala", r"\bpala\b|\bnutmeg\b"),
    ("kayu manis", r"\bkayu\s*manis\b|\bcinnamon\b"),
    ("cengkeh", r"\bcengkeh\b|\bcengkih\b|\bclove\b"),
    ("kapulaga", r"\bkapulaga\b|\bkapolaga\b|\bcardamom\b"),
    ("bunga lawang", r"\blawang\b|\bpekak\b|\bstar\s*anise\b"),
    ("bumbu kari", r"\bkari\b|\bkare\b|\bcurry\b|\bgulai\s*instan\b|\bbumbu\s*gulai\b"),
    ("lada hitam", r"\blada\s*hitam\b|\bblack\s*pepper\b"),
    ("merica", r"\bmerica\b|\blada\b|\bmrica\b|\bpepper\b|\bmerika\b"),
    ("terasi", r"\bterasi\b|\btrasi\b|\bbelacan\b"),
    ("kecap manis", r"\bkecap\s*manis\b|\bkecap\b(?!\s*(asin|ikan|inggris|raja|jepang|hitam\s*asin))|\bsoy\s*sauce\s*sweet\b|\bbango\b|\bsedaap\s*kecap\b"),
    ("kecap asin", r"\bkecap\s*asin\b|\bsoy\s*sauce\b|\bshoyu\b|\bkikkoman\b"),
    ("kecap inggris", r"\bkecap\s*inggris\b|\bworcester|\blea\s*perrin"),
    ("kecap ikan", r"\bkecap\s*ikan\b|\bfish\s*sauce\b"),
    ("saus tiram", r"\b(saus|saos)\s*tiram\b|(?<!jamur )\btiram\b|\bsaori\b|\boyster\b"),
    ("saus teriyaki", r"\bteriyaki\b"),
    ("saus sambal", r"\b(saus|saos)\s*(sambal|sambel|cabai|cabe|pedas)\b|\bsambal\s*(botol|abc|sachet|saset)\b"),
    ("saus tomat", r"\bsaus\s*tomat\b|\bsaos\s*tomat\b|\bketchup\b|\bsambal\s*tomat\b"),
    ("saus sambal", r"\bsaus\s*sambal\b|\bsaos\s*sambal\b|\bsaus\s*cabai\b|\bsaus\s*pedas\b|\bsambal\s*botol\b|\bsambal\s*abc\b|\bsaus\s*cabe\b|\bsaos\s*cabe\b|\bsaus\b|\bsaos\b|\bsauce\b"),
    ("minyak wijen", r"\bwijen\b|\bsesame\b"),
    ("mentega", r"\bmentega\b|\bmargarin\b|\bmargarine\b|\bbutter\b|\bblue\s*band\b|\bbluband\b|\bunsalted\b"),
    ("santan", r"\bsantan\b|\bkelapa\b|\bkara\b|\bcoconut\b"),
    ("gula merah", r"\bgula\s*(merah|jawa|aren|batok|palem|kelapa)\b"),
    ("tauco", r"\btauco\b|\btaoco\b"),
    ("petis", r"\bpetis\b"),
    ("kaldu", r"\bkaldu\b|\broyko\b|\bmotto\b|\bmecin\b|\bpenyedap\b|\bmasako\b|\broyco\b|\bmsg\b|\bmicin\b|\bvetsin\b|\bsasa\b|\bajinomoto\b|\bmiwon\b|\bstock\b|\bsapi\s*bubuk\b|\bayam\s*bubuk\b|\bbumbu\s*instan\b|\bladaku\b|\bmagic\b"),
    ("cuka", r"\bcuka\b|\bcuka\b|\bvinegar\b"),
    ("madu", r"\bmadu\b|\bhoney\b"),
    ("kacang mete", r"\bmete\b|\bmede\b"),
    ("wijen sangrai", r"\bwijen\s*sangrai\b"),
    ("oregano", r"\boregano\b|\bparsley\b|\bpeterseli\b|\bthyme\b|\brosemary\b|\bbay\s*leaf\b"),
    ("mayones", r"\bmayo\b|\bmayones\b|\bmayonaise\b|\bmayonnaise\b"),
    ("vanili", r"\bvanili\b|\bvanila\b|\bvanilla\b"),
    ("baking powder", r"\bbaking\b|\bsoda\s*kue\b|\bpengembang\b"),
    # bumbu pokok (dikenali, nanti tidak dihitung)
    ("garam", r"\bgaram\b|\bgarem\b|\bsalt\b"),
    ("gula", r"\bgula\b|\bsugar\b"),
    ("minyak goreng", r"\bminyak\b|\boil\b"),
    ("air", r"\bair\b|\bwater\b|\bes\s*batu\b"),
]

# Bahan dasar dapur: dianggap selalu tersedia, tidak dipakai sebagai fitur
PANTRY = {"garam", "gula", "minyak goreng", "air", "kaldu"}

# Bahan "gabungan" dicek lebih dulu agar 'kaldu ayam' tidak terbaca ayam,
# 'kecap ikan' tidak terbaca ikan, 'mie telur' tidak terbaca telur, dst.
PRIORITY = ["kaldu", "kecap ikan", "kecap asin", "kecap inggris", "kecap manis", "saus tiram",
            "saus teriyaki", "saus sambal", "saus tomat", "minyak wijen", "tepung panir", "tepung bumbu",
            "tepung maizena", "tepung beras", "tepung tapioka", "mie", "daun pisang",
            "daun bawang", "bawang goreng", "telur asin", "telur", "ikan asin", "ikan teri"]
_p = {n: i for i, n in enumerate(PRIORITY)}
CANON = sorted(CANON, key=lambda x: _p.get(x[0], len(PRIORITY)))
# saus sambal hanya untuk kata 'saus/sambal botol', setelah semua bahan lain gagal
_last = [c for c in CANON if c[0] == "saus sambal" and r"\bsaus\b|" in c[1]]
CANON = [c for c in CANON if c not in _last] + _last
CANON_RE = [(n, re.compile(p)) for n, p in CANON]
CANON_NAMES = list(dict.fromkeys(n for n, _ in CANON))


def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"\(.*?\)", " ", s)              # keterangan dalam kurung
    s = re.sub(r"\b\d+\s*[/.,]?\s*\d*\b", " ", s)  # angka & pecahan
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\b(\w+)\s*2\b", r"\1", s)      # kecil2 -> kecil
    s = UNIT_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def canon_one(s):
    """Satu baris bahan mentah -> nama bahan baku (atau None)."""
    s = clean_text(s)
    if not s:
        return None
    for n, p in CANON_RE:
        if p.search(s):
            return n
    return None


def parse_cookpad(ingredients):
    """'1 kg ayam (potong)--2 siung bawang putih--...' -> daftar bahan baku unik."""
    out = []
    for part in re.split(r"--|\n|;", str(ingredients)):
        n = canon_one(part)
        if n and n not in out:
            out.append(n)
    return out

import re

# Normalisasi ejaan judul resep Cookpad
TITLE_FIX = [
    (r"\btelor\b", "telur"), (r"\bsambel\b", "sambal"), (r"\bsaos\b", "saus"),
    (r"\bcabe\b", "cabai"), (r"\bijo\b", "hijau"), (r"\bgule\b", "gulai"),
    (r"\bsop\b", "sup"), (r"\bsoup\b", "sup"), (r"\bkrispi\b", "crispy"),
    (r"\bkrispy\b", "crispy"), (r"\boseng\s+oseng\b", "oseng"), (r"\btumis\b", "oseng"),
    (r"\bcah\b", "oseng"), (r"\bmendoan\b", "mendoan"), (r"\bpenyet\b", "geprek"),
    (r"\brica\s*rica\b", "rica"), (r"\bbaceman\b", "bacem"), (r"\bkecap\b", "kecap"),
    (r"\bbeef\b", "sapi"), (r"\bdaging\s+sapi\b", "sapi"), (r"\bdaging\b", "sapi"),
    (r"\bdadar\s+telur\b", "telur dadar"), (r"\bceplok\s+telur\b", "telur ceplok"),
    (r"\bbalado\s+telur\b", "telur balado"), (r"\bbalado\s+udang\b", "udang balado"),
    (r"\bbalado\s+tahu\b", "tahu balado"), (r"(?<!nasi )(?<!mie )(?<!sambal )\bgoreng\s+ayam\b", "ayam goreng"),
    (r"(?<!nasi )(?<!mie )(?<!sambal )\bgoreng\s+tempe\b", "tempe goreng"), (r"(?<!nasi )(?<!mie )(?<!sambal )\bgoreng\s+udang\b", "udang goreng"),
    (r"(?<!nasi )(?<!mie )(?<!sambal )\bgoreng\s+ikan\b", "ikan goreng"), (r"\bbakar\s+ikan\b", "ikan bakar"),
    (r"\borek\s+tempe\b", "tempe orek"), (r"\bkering\s+tempe\b", "tempe orek"),
    (r"\btempe\s+kering\b", "tempe orek"), (r"\borak\s*arik\b", "orakarik"),
]

# (nama menu, kategori, pola regex pada judul) -- urutan penting: yang spesifik dulu
MENU_RULES = [
    ("Nasi Goreng", "Nasi & Mie", r"\bnasi goreng\b"),
    ("Sambal Goreng", "Tahu & Tempe", r"\bsambal goreng\b"),
    ("Mie Ayam", "Nasi & Mie", r"\bmie ayam\b|\bmi ayam\b"),
    ("Ayam Geprek", "Lauk Ayam", r"\bayam geprek\b|\bgeprek ayam\b"),
    ("Nugget Ayam", "Lauk Ayam", r"\bnugget\b"),
    ("Ayam Goreng Tepung", "Lauk Ayam", r"\bayam\b.*\b(tepung|crispy|fried chicken)\b|\b(crispy|fried) chicken\b"),
    ("Ayam Goreng Bumbu", "Lauk Ayam", r"\bayam goreng\b"),
    ("Ayam Bakar", "Lauk Ayam", r"\bayam bakar\b"),
    ("Ayam Kecap", "Lauk Ayam", r"\bayam\b.*\bkecap\b|\bsemur ayam\b"),
    ("Opor Ayam", "Lauk Ayam", r"\bopor\b"),
    ("Soto Ayam", "Sup & Soto", r"\bsoto ayam\b"),
    ("Sup Ayam", "Sup & Soto", r"\bsup ayam\b|\bsayur sup\b"),
    ("Ayam Rica-Rica", "Lauk Ayam", r"\bayam\b.*\brica\b|\brica\b.*\bayam\b"),
    ("Rendang Sapi", "Lauk Sapi & Kambing", r"\brendang\b"),
    ("Semur Daging Sapi", "Lauk Sapi & Kambing", r"\bsemur sapi\b|\bsapi\b.*\bkecap\b"),
    ("Sapi Lada Hitam", "Lauk Sapi & Kambing", r"\blada hitam\b"),
    ("Sapi Teriyaki", "Lauk Sapi & Kambing", r"\bsapi\b.*\bteriyaki\b|\bteriyaki\b.*\bsapi\b"),
    ("Bakso", "Sup & Soto", r"^bakso\b|\bbakso (sapi|kuah|urat|daging)\b"),
    ("Sup Iga Sapi", "Sup & Soto", r"\bsup iga\b|\bsup sapi\b|\bsup buntut\b"),
    ("Sate", "Lauk Sapi & Kambing", r"\bsate\b"),
    ("Tongseng Kambing", "Lauk Sapi & Kambing", r"\btongseng\b"),
    ("Gulai Kambing", "Lauk Sapi & Kambing", r"\bgulai kambing\b|\bkari kambing\b|\bkare kambing\b"),
    ("Sup Kambing", "Sup & Soto", r"\bsup kambing\b|\bsop kambing\b"),
    ("Telur Dadar", "Lauk Telur", r"\btelur dadar\b|\bdadar\b"),
    ("Telur Ceplok", "Lauk Telur", r"\btelur ceplok\b|\bceplok\b"),
    ("Orak-Arik Telur", "Lauk Telur", r"\borakarik\b"),
    ("Telur Balado", "Lauk Telur", r"\btelur balado\b|\btelur\b.*\bbalado\b"),
    ("Semur Telur", "Lauk Telur", r"\bsemur telur\b|\btelur\b.*\bkecap\b"),
    ("Tahu Telur", "Tahu & Tempe", r"^tahu telur\b|\btelur tahu\b"),
    ("Tempe Mendoan", "Tahu & Tempe", r"\bmendoan\b"),
    ("Tempe Bacem", "Tahu & Tempe", r"\bbacem\b"),
    ("Tempe Orek", "Tahu & Tempe", r"\btempe orek\b"),
    ("Tempe Goreng", "Tahu & Tempe", r"\btempe goreng\b|\btempe crispy\b"),
    ("Oseng Tempe", "Tahu & Tempe", r"\boseng\b.*\btempe\b"),
    ("Tahu Isi", "Tahu & Tempe", r"\btahu isi\b"),
    ("Perkedel Tahu", "Tahu & Tempe", r"\bperkedel tahu\b"),
    ("Pepes Tahu", "Tahu & Tempe", r"\bpepes tahu\b"),
    ("Sapo Tahu", "Tahu & Tempe", r"\bsapo tahu\b"),
    ("Semur Tahu", "Tahu & Tempe", r"\bsemur tahu\b|\btahu\b.*\bkecap\b"),
    ("Tahu Balado", "Tahu & Tempe", r"\btahu balado\b|\btahu\b.*\bbalado\b"),
    ("Oseng Tahu", "Tahu & Tempe", r"\boseng\b.*\btahu\b"),
    ("Udang Saus Padang", "Seafood", r"\bsaus padang\b"),
    ("Udang Saus Tiram", "Seafood", r"\budang\b.*\bsaus tiram\b"),
    ("Udang Saus Mentega", "Seafood", r"\budang\b.*\bmentega\b"),
    ("Udang Asam Manis", "Seafood", r"\budang\b.*\basam manis\b"),
    ("Udang Balado", "Seafood", r"\budang balado\b|\budang\b.*\bbalado\b"),
    ("Udang Goreng Tepung", "Seafood", r"\budang\b.*\b(tepung|crispy)\b|^udang goreng\b"),
    ("Oseng Udang", "Seafood", r"\boseng\b.*\budang\b"),
    ("Ikan Asam Manis", "Seafood", r"\bikan\b.*\basam manis\b|\b(nila|kakap|gurame|gurami)\b.*\basam manis\b"),
    ("Ikan Bakar", "Seafood", r"\bikan bakar\b|\b(nila|kembung|bawal|gurame|gurami|patin) bakar\b"),
    ("Pepes Ikan", "Seafood", r"\bpepes\b.*\b(ikan|nila|mas|tongkol|kembung|patin)\b"),
    ("Gulai Ikan", "Seafood", r"\bgulai\b.*\b(ikan|patin|tongkol|kakap|nila)\b"),
    ("Tongkol Suwir Pedas", "Seafood", r"\btongkol\b.*\b(suwir|balado|sambal|pedas|cabai|rica)\b|\b(suwir|balado|sambal|pedas)\b.*\btongkol\b"),
    ("Ikan Goreng", "Seafood", r"\bikan goreng\b|\b(nila|kembung|bawal|lele|mujair|gurame|gurami) goreng\b"),
]

_fix = [(re.compile(a), b) for a, b in TITLE_FIX]
_rules = [(n, k, re.compile(p)) for n, k, p in MENU_RULES]


def norm_title(t):
    t = str(t).lower()
    t = re.sub(r"[^a-z ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for a, b in _fix:
        t = a.sub(b, t)
    return re.sub(r"\s+", " ", t).strip()


def menu_of(title):
    t = norm_title(title)
    for n, k, p in _rules:
        if p.search(t):
            return n, k
    return None, None

# Alias tambahan untuk bahasa sehari-hari dan nama merek
ALIAS = {n: n for n in CANON_NAMES}
ALIAS.update({
    "telor": "telur", "telur ayam": "telur",
    "cabe rawit": "cabai rawit", "rawit": "cabai rawit", "cabe ijo": "cabai hijau",
    "baput": "bawang putih", "bamer": "bawang merah",
    "brambang": "bawang merah", "bombay": "bawang bombay",
    "toge": "tauge", "kecap": "kecap manis", "tahu putih": "tahu", "tahu kuning": "tahu",
    "tahu sutra": "tahu", "ayam fillet": "ayam", "dada ayam": "ayam", "paha ayam": "ayam",
    "sapi": "daging sapi", "daging giling": "daging sapi cincang",
    "kambing": "daging kambing", "sarden": "ikan sarden kaleng", "tongkol": "ikan tongkol",
    "tuna": "ikan tongkol", "nila": "ikan", "lele": "ikan", "kembung": "ikan",
    "mie instan": "mie", "indomie": "mie", "mi": "mie", "nasi putih": "nasi",
    "nasi sisa": "nasi", "terong ungu": "terong", "jagung manis": "jagung",
    "sereh": "serai", "laos": "lengkuas", "kunir": "kunyit", "maizena": "tepung maizena",
    "terigu": "tepung terigu", "sawi hijau": "sawi",
    "sawi putih": "sawi", "pakcoy": "sawi", "kubis": "kol", "kentang": "kentang",
    "santan kara": "santan", "kelapa": "santan", "margarin": "mentega", "butter": "mentega",
    "trasi": "terasi", "micin": "kaldu", "penyedap": "kaldu",
    "saos tomat": "saus tomat", "saos tiram": "saus tiram", "kemangi": "daun kemangi",
    "salam": "daun salam", "jeruk": "jeruk nipis", "lemon": "jeruk nipis", "pete": "pete",
    "petai": "pete", "buncis": "buncis", "kacang": "kacang panjang", "udang": "udang",
    # bahasa Inggris
    "chicken": "ayam", "egg": "telur", "eggs": "telur", "beef": "daging sapi",
    "shrimp": "udang", "prawn": "udang", "fish": "ikan", "tofu": "tahu", "tempeh": "tempe",
    "rice": "nasi", "noodle": "mie", "noodles": "mie", "garlic": "bawang putih", "shallot": "bawang merah",
    "onion": "bawang bombay", "ginger": "jahe",
    "tomato": "tomat", "potato": "kentang", "carrot": "wortel", "cabbage": "kol", "spinach": "bayam",
    "lamb": "daging kambing", "goat": "daging kambing", "coconut milk": "santan", "corn": "jagung",
    "mushroom": "jamur", "cheese": "keju", "milk": "susu", "sausage": "sosis", "squid": "cumi",
})

# Golongan: kata umum / tidak baku yang mewakili beberapa jenis bahan sekaligus.
# Contoh: orang menulis "cabe" tanpa menyebut jenisnya -> dianggap punya cabai merah, rawit, dan hijau.
GOLONGAN = {
    "cabai (semua jenis)": ["cabai merah", "cabai rawit", "cabai hijau"],
    "bawang (merah & putih)": ["bawang merah", "bawang putih"],
    "daging sapi (semua potongan)": ["daging sapi", "daging sapi cincang"],
    "saus (sambal & tomat)": ["saus sambal", "saus tomat"],
    "tepung (terigu & tepung bumbu)": ["tepung terigu", "tepung bumbu"],
}
GOLONGAN_RE = [(g, re.compile(p)) for g, p in [
    ("cabai (semua jenis)", r"\b(cabai|cabe|cabay|lombok|lombo|chili|chilli|chilies|chillies)\b"
                            r"(?!\s+(merah|rawit|hijau|ijo|ijau|keriting|kering|bubuk|besar|setan))"),
    ("bawang (merah & putih)", r"(?<!daun )\b(bawang|bwg|bawng|bawan)\b"
                               r"(?!\s+(merah|putih|bombay|bombai|daun|goreng|prei|pre|perei|bubuk))"),
    ("daging sapi (semua potongan)", r"\b(daging|meat)\b(?!\s+(sapi|kambing|ayam|cincang|giling|domba))"),
    ("saus (sambal & tomat)", r"\b(saus|saos)\b(?!\s+(sambal|sambel|tomat|tiram|teriyaki|cabai|cabe|pedas|"
                              r"inggris|padang|mentega|bbq|barbeque|ikan))"),
    ("tepung (terigu & tepung bumbu)", r"\btepung\b(?!\s+(terigu|beras|maizena|tapioka|bumbu|roti|panir|"
                                       r"sagu|ketan|jagung|kanji))"),
]]
for _g, _kata in [("cabai (semua jenis)", "cabe cabai cabay lombok chili chilli"),
                  ("bawang (merah & putih)", "bawang"), ("daging sapi (semua potongan)", "daging meat"),
                  ("saus (sambal & tomat)", "saus saos"), ("tepung (terigu & tepung bumbu)", "tepung")]:
    for _k in _kata.split():
        ALIAS[_k] = _g

# Kelompok bahan yang di dapur bisa saling menggantikan
SETARA = [
    {"cabai merah", "cabai rawit", "cabai hijau", "cabai kering", "cabai bubuk", "saus sambal"},
    {"merica", "lada hitam"},
    {"tepung terigu", "tepung bumbu"},
    {"tepung maizena", "tepung tapioka"},
    {"ikan", "ikan tongkol"},
    {"daging sapi", "daging sapi cincang", "iga sapi"},
    {"santan", "susu"},
    {"sawi", "bayam", "kangkung"},
    {"daun bawang", "seledri"},
    {"jeruk nipis", "asam jawa"},
    {"kecap manis", "gula merah"},
]

# Bumbu pelengkap: bukan bahan "bintang" sebuah masakan
BUMBU_PELENGKAP = {"cabai merah", "cabai rawit", "cabai hijau", "cabai kering", "cabai bubuk", "bawang merah",
                   "bawang putih", "bawang bombay", "daun bawang", "seledri", "kecap manis", "kecap asin",
                   "kecap inggris", "kecap ikan", "saus tiram", "saus sambal", "saus tomat", "saus teriyaki",
                   "tomat", "jahe", "kunyit", "lengkuas", "kencur", "serai", "daun salam", "daun jeruk",
                   "kemiri", "ketumbar", "merica", "lada hitam", "terasi", "jeruk nipis", "asam jawa",
                   "gula merah", "daun kemangi", "daun pandan", "minyak wijen", "mentega", "bawang goreng"}

# Bumbu dasar: hampir selalu ada di dapur (bisa dimatikan di UI)
BUMBU_DASAR = {"bawang merah", "bawang putih", "merica"}

# Tips substitusi ala koki bahan terbatas
SUBSTITUSI = {
    "santan": "susu cair + 1 sdm kemiri sangrai yang dihaluskan",
    "kecap manis": "kecap asin + gula merah, dimasak sampai mengental",
    "saus tiram": "kecap asin + sedikit gula + sejumput kaldu bubuk",
    "saus tomat": "tomat segar yang dihaluskan + gula + sedikit cuka",
    "saus sambal": "cabai halus + tomat + sedikit gula dan cuka",
    "tepung maizena": "tepung tapioka/kanji dengan takaran sama",
    "tepung panir": "remahan roti tawar atau kerupuk yang ditumbuk",
    "tepung bumbu": "terigu + bawang putih bubuk + merica + garam",
    "lada hitam": "merica biasa yang ditumbuk kasar",
    "terasi": "sedikit kecap ikan atau ebi sangrai",
    "kemiri": "kacang tanah/mete sangrai, sedikit saja",
    "daun jeruk": "parutan kulit jeruk nipis",
    "serai": "boleh dilewati, atau sedikit parutan kulit jeruk",
    "lengkuas": "jahe sedikit, atau dilewati",
    "kunyit": "kunyit bubuk ½ sdt",
    "jahe": "jahe bubuk ½ sdt",
    "daun salam": "boleh dilewati",
    "bawang bombay": "bawang merah yang lebih banyak",
    "daun bawang": "seledri atau bawang goreng sebagai taburan",
    "mentega": "minyak goreng + sedikit susu",
    "jeruk nipis": "asam jawa atau cuka sedikit",
    "asam jawa": "tomat hijau atau jeruk nipis",
    "gula merah": "gula pasir + sedikit kecap manis",
    "tomat": "saus tomat 1–2 sdm",
    "telur": "untuk perekat adonan: 1 sdm terigu + 3 sdm air",
    "tepung terigu": "tepung beras atau tepung bumbu",
    "daun pisang": "aluminium foil (untuk pepes)",
    "daun kemangi": "daun jeruk atau dilewati",
    "cabai merah": "cabai rawit (lebih sedikit) atau saus sambal",
    "cabai rawit": "cabai merah atau saus sambal",
    "ketumbar": "ketumbar bubuk ½ sdt",
    "saus teriyaki": "kecap manis + kecap asin + jahe + sedikit madu",
    "kecap asin": "kecap manis sedikit + garam",
    "paprika": "cabai merah besar tanpa biji",
}

# Ide darurat Chef untuk bahan yang sangat minim (aturan, bukan model AI)
DARURAT = {
    "telur": "Telur ceplok kecap: ceplok setengah matang, siram kecap manis + irisan cabai.",
    "mie": "Mie nyemek: rebus mie, tumis bawang, masukkan mie + sedikit kuah + telur kocok.",
    "nasi": "Nasi goreng mentega: tumis bawang putih di mentega/minyak, nasi, kecap, garam.",
    "tempe": "Tempe goreng bawang: rendam air garam + bawang putih 10 menit, goreng kering.",
    "tahu": "Tahu kecap: goreng tahu, siram kecap + bawang goreng + cabai.",
    "ikan sarden kaleng": "Sarden tumis tomat: tumis bawang, masukkan sarden + tomat, beri jeruk.",
    "kangkung": "Cah kangkung bawang putih: api besar, 2 menit, beri sedikit kecap asin.",
    "kentang": "Kentang balado kering: goreng kentang korek api, aduk sambal cabai.",
    "ayam": "Ayam goreng bawang putih: ungkep dengan garam + bawang putih, goreng.",
    "udang": "Udang goreng mentega bawang putih: 3 menit saja di wajan.",
    "kol": "Kol goreng/oseng kol telur: tumis kol, masukkan telur, orak-arik.",
    "tauge": "Tumis tauge kilat: tumis bawang, tauge 1 menit, sedikit kecap asin.",
    "sosis": "Sosis saus asam manis: tumis sosis, saus tomat + saus sambal + bawang bombay.",
    "ikan teri": "Teri balado: goreng teri sampai kering, aduk dengan sambal cabai-bawang; tambah kacang tanah goreng jadi teri kacang.",
    "ikan asin": "Ikan asin cabai hijau: goreng ikan asin, tumis cabai hijau + bawang, campur.",
    "kacang panjang": "Oseng kacang panjang: tumis bawang + cabai, kacang panjang, sedikit kecap.",
    "terong": "Terong penyet: goreng terong, ulek sambal bawang, penyet di atasnya.",
    "jamur": "Jamur crispy: baluri jamur tiram dengan tepung bumbu, goreng kering.",
    "kornet": "Kornet telur: tumis bawang bombay, kornet, masukkan telur kocok, orak-arik.",
}


def setara(b):
    for g in SETARA:
        if b in g:
            return g - {b}
    return set()


# Kata pengisi dalam kalimat sehari-hari (dibuang sebelum bahan dicari)
PENGISI = set("""di dalam rumah kulkas dapur ada aku saya gue gw kami kita punya tinggal sisa sisanya cuma hanya
masih lagi nih sih deh dong aja saja doang yang yg ini itu juga mau ingin pengen bisa masak apa ya kok
semalam kemarin kemaren tadi pagi siang malam beberapa sedikit dikit banyak setengah separuh seperempat
lumayan kira kira sekitar udah sudah hampir mau busuk layu habis abis baru beli stok persediaan bahan bahannya
terus trus lalu plus with and the some have i my of a an in fridge sekilo sekotak sebungkus sepapan
sebutir seikat segenggam sepotong seplastik sekantong sebiji secukupnya kilo
dll dsb dst etc lainnya lain lain2 macam macamnya sejenisnya sebagainya pokoknya kayaknya kayak seperti""".split())

# Akhiran percakapan yang dibuang bila kata dasarnya dikenali: telornya -> telor, cabeku -> cabe
AKHIRAN = ("nya", "ku", "mu")


def dasar_kata(w):
    for a in AKHIRAN:
        if w.endswith(a) and len(w) - len(a) >= 3:
            b = w[: -len(a)]
            if b in ALIAS or canon_one(b) or any(p.search(b) for _, p in GOLONGAN_RE):
                return b
    return w

# Kata keterangan yang ikut "ditelan" bersama bahan di depannya (mis. 'tahu putih', 'telur ayam')
TELAN = {
    "telur": {"ayam", "bebek", "kampung", "omega"},
    "kaldu": {"ayam", "sapi", "udang", "jamur", "bubuk", "blok"},
    "mie": {"telur", "instan", "kering", "basah", "goreng", "kuning"},
    "tahu": {"putih", "kuning", "sutra", "cina", "pong", "bandung"},
    "sawi": {"putih", "hijau"},
    "ayam": {"kampung", "negeri", "broiler", "fillet", "filet", "potong"},
}
TELAN_UMUM = {"segar", "beku", "kaleng", "bubuk", "besar", "kecil", "muda", "tua"}


def pecah_input(teks):
    parts = re.split(r",|;|\n|\+|&|/|\.|\bdan\b|\bsama\b|\bserta\b|\bterus\b|\bplus\b|\band\b|\bwith\b",
                     str(teks).lower())
    return [p.strip() for p in parts if p.strip()]


def kenali(item):
    """Satu potongan teks -> daftar (teks_asli, bahan_baku atau None, cara).
    Satu potongan bisa berisi beberapa bahan, mis. 'telur tempe cabai'."""
    asli = re.sub(r"\s+", " ", item.strip().lower())
    if asli in ALIAS:
        b = ALIAS[asli]
        return [(asli, b, "digolongkan" if b in GOLONGAN else "dikenali" if b == asli else "diseragamkan")]
    teks = clean_text(asli.replace("-", " "))
    teks = " " + " ".join(dasar_kata(w) for w in teks.split()) + " "
    hasil = []
    # 0) kata umum tanpa jenis (cabe, bawang, daging, ...) -> golongan
    for g, p in GOLONGAN_RE:
        for m in p.finditer(teks):
            hasil.append((m.start(), m.group(0).strip(), g, "digolongkan"))
            teks = teks[:m.start()] + " " * (m.end() - m.start()) + teks[m.end():]
    # 1) cari semua bahan dengan kamus (yang lebih spesifik dulu), tandai bagian yang sudah terpakai
    for n, p in CANON_RE:
        for m in p.finditer(teks):
            a, z = m.start(), m.end()
            while True:   # telan kata keterangan sesudahnya
                nx = re.match(r"\s+([a-z]+)", teks[z:])
                if nx and (nx.group(1) in TELAN.get(n, set()) or nx.group(1) in TELAN_UMUM):
                    z += nx.end()
                else:
                    break
            frasa = re.sub(r"\s+", " ", teks[a:z]).strip()
            if not frasa:
                continue
            hasil.append((a, frasa, n, "dikenali" if frasa == n else "diseragamkan"))
            teks = teks[:a] + " " * (z - a) + teks[z:]
    # 2) kata sisa: alias / bahasa tidak baku / salah ketik
    kata = list(re.finditer(r"[a-z]+", teks))
    lewati = set()
    for i, m in enumerate(kata):
        w = m.group(0)
        if i in lewati or w in PENGISI or len(w) < 3:
            continue
        if i + 1 < len(kata):            # salah ketik dua kata, mis. 'bawng putih' -> bawang putih
            dua = w + " " + kata[i + 1].group(0)
            c2 = difflib.get_close_matches(dua, [k for k in ALIAS if " " in k], n=1, cutoff=0.88)
            if c2:
                hasil.append((m.start(), dua, ALIAS[c2[0]], "koreksi ejaan"))
                lewati.add(i + 1)
                continue
        if w in ALIAS:
            hasil.append((m.start(), w, ALIAS[w], "digolongkan" if ALIAS[w] in GOLONGAN else "diseragamkan"))
            continue
        c = difflib.get_close_matches(w, ALIAS.keys(), n=1, cutoff=0.8)
        if c:
            hasil.append((m.start(), w, ALIAS[c[0]], "koreksi ejaan"))
        else:
            sug = difflib.get_close_matches(w, ALIAS.keys(), n=1, cutoff=0.7)
            hasil.append((m.start(), w, None, f"mungkin maksudnya '{sug[0]}'?" if sug else "tidak dikenali"))
    hasil.sort()
    return [(f, b, c) for _, f, b, c in hasil]


def baca_kulkas(teks):
    """Teks bebas -> (daftar bahan baku unik, catatan pengenalan per kata/frasa)."""
    bahan, catatan = [], []
    for it in pecah_input(teks):
        for asli, baku, cara in kenali(it):
            catatan.append((asli, baku, cara))
            for b in GOLONGAN.get(baku, [baku] if baku else []):
                if b not in bahan:
                    bahan.append(b)
    return bahan, catatan

def tokenizer_bahan(s):
    # satu bahan = satu token utuh ('bawang merah', bukan 'bawang' + 'merah')
    return [b.strip() for b in str(s).split(",") if b.strip()]


class KulkasBicara:
    def __init__(self, resep, info, k=3, bobot=(0.7, 0.2, 0.1), ambang=0.35, penalti_inti=0.7):
        self.resep = resep.reset_index(drop=True)
        self.info = info.set_index("menu")
        self.vec = TfidfVectorizer(tokenizer=tokenizer_bahan, lowercase=False, token_pattern=None)
        self.X = self.vec.fit_transform(self.resep.bahan)      # baris sudah ternormalisasi L2
        self.vocab = self.vec.vocabulary_
        self.idf = self.vec.idf_
        self.menus = self.resep.menu.values
        self.menu_list = sorted(set(self.menus))
        self.idx_menu = {m: np.where(self.menus == m)[0] for m in self.menu_list}
        self.freq = {}
        for m, g in self.resep.groupby("menu"):
            c = collections.Counter(b for s in g.bahan for b in tokenizer_bahan(s))
            self.freq[m] = {b: v / len(g) for b, v in c.items()}
        self.utama = {m: tokenizer_bahan(self.info.at[m, "bahan_utama"]) for m in self.menu_list}
        # kandidat 'beli 1 bahan' = bahan yang menjadi bahan utama suatu menu
        self.kandidat_beli = sorted({b for m in self.menu_list for b in self.utama[m]})
        self.k, self.bobot, self.ambang, self.penalti_inti = k, bobot, ambang, penalti_inti
        # bahan inti = bahan utama yang paling sering muncul (mis. tempe untuk Tempe Orek)
        self.inti = {m: (self.utama[m][0] if self.utama[m] else None) for m in self.menu_list}

    # --- vektor masukan ---
    def vektor(self, bobot_bahan):
        q = np.zeros(len(self.vocab))
        for b, w in bobot_bahan.items():
            j = self.vocab.get(b)
            if j is not None:
                q[j] = max(q[j], w * self.idf[j])
        n = np.linalg.norm(q)
        return q / n if n else q

    def cakupan(self, m, punya):
        det, total = [], 0.0
        for b in self.utama[m]:
            if b in punya:
                det.append((b, "punya", None)); total += 1
            else:
                alt = sorted(x for x in setara(b) if x in punya)
                if alt:
                    det.append((b, "pengganti", alt[0])); total += 0.75
                else:
                    det.append((b, "kurang", None))
        return (total / len(self.utama[m]) if self.utama[m] else 0.0), det

    def rekomendasi(self, bahan, busuk=(), bumbu_dasar=True, maks_menit=None, n=3):
        diketik = [b for b in bahan if b not in PANTRY]
        punya = set(diketik)
        w = {b: 1.0 for b in punya}
        if bumbu_dasar:
            for b in BUMBU_DASAR:
                w.setdefault(b, 0.6)
            punya |= BUMBU_DASAR
        for b in list(w):
            for x in setara(b):
                w.setdefault(x, 0.5)
        q = self.vektor(w)
        if not q.any():
            return []
        sims = np.asarray(self.X @ q).ravel()               # cosine similarity ke setiap resep
        inti = set(diketik) - BUMBU_DASAR or set(diketik)
        inti_luas = inti | {x for b in inti for x in setara(b)}
        a, c, d = self.bobot
        hasil = []
        for m, idx in self.idx_menu.items():
            if maks_menit and self.info.at[m, "estimasi_waktu_menit"] > maks_menit:
                continue
            # menu harus memakai minimal satu bahan yang diketik pengguna
            if not any(self.freq[m].get(x, 0) >= 0.2 or x in self.utama[m] for x in inti_luas):
                continue
            urut = idx[np.argsort(sims[idx])[::-1]]
            knn = float(sims[urut[: self.k]].mean())
            cak, det = self.cakupan(m, punya)
            selamat = [b for b in busuk if self.freq[m].get(b, 0) >= 0.25 or b in self.utama[m]]
            bonus = len(selamat) / len(busuk) if busuk else 0.0
            skor = a * knn + c * cak + d * bonus
            inti = self.inti[m]
            inti_ada = inti is None or inti in punya or bool(setara(inti) & punya)
            if not inti_ada:          # bahan bintangnya belum ada -> turunkan peringkat
                skor *= self.penalti_inti
            hasil.append(dict(menu=m, skor=skor, knn=knn, cakupan=cak, detail=det, diselamatkan=selamat,
                              contoh=int(urut[0]), inti=inti, inti_ada=inti_ada))
        hasil.sort(key=lambda r: -r["skor"])
        return hasil[:n]

    def saran_beli(self, bahan, **kw):
        """Koki bahan terbatas: 1 bahan apa yang paling menaikkan skor menu terbaik?"""
        awal = self.rekomendasi(bahan, n=1, **kw)
        s0 = awal[0]["skor"] if awal else 0.0
        milik = [b for b in bahan if b not in PANTRY and b not in BUMBU_DASAR] or list(bahan)
        # utamakan bahan 'bintang' (bukan bumbu), mis. teri -> sarankan tempe untuk kering tempe teri
        milik = [b for b in milik if b not in BUMBU_PELENGKAP] or milik
        terbaik = None
        for x in self.kandidat_beli:
            if x in bahan:
                continue
            # menu harus memakai bahan yang dibeli DAN bahan yang sudah dimiliki pengguna
            r = [h for h in self.rekomendasi(list(bahan) + [x], n=10, **kw)
                 if x in self.utama[h["menu"]] and any(self.freq[h["menu"]].get(b, 0) >= 0.1 for b in milik)]
            if r and (terbaik is None or r[0]["skor"] > terbaik[1]["skor"]):
                terbaik = (x, r[0])
        if terbaik and terbaik[1]["skor"] > s0 + 0.05:
            return terbaik[0], terbaik[1], s0
        return None

model = KulkasBicara(resep, info)

INGGRIS = [  # frasa dulu, baru kata
    (r"\bfried rice\b", "nasi goreng"), (r"\bsweet (and|&) sour\b", "asam manis"),
    (r"\bblack pepper\b", "lada hitam"), (r"\boyster sauce\b", "saus tiram"),
    (r"\bsalted egg\b", "telur asin"), (r"\bfried\b", "goreng"), (r"\bchicken\b", "ayam"),
    (r"\beggs?\b", "telur"), (r"\b(shrimp|prawns?)\b", "udang"), (r"\bfish\b", "ikan"),
    (r"\btofu\b", "tahu"), (r"\btempeh\b", "tempe"), (r"\bsoup\b", "sup"), (r"\brice\b", "nasi"),
    (r"\bnoodles?\b", "mie"), (r"\b(lamb|goat|mutton)\b", "kambing"), (r"\bcurry\b", "kari"),
    (r"\bsatay\b", "sate"), (r"\bmeatballs?\b", "bakso"), (r"\bspicy\b", "pedas"),
    (r"\bgrilled\b", "bakar"), (r"\bsteamed\b", "kukus"), (r"\bsauce\b", "saus"),
    (r"\bbutter\b", "mentega"), (r"\bomelet(te)?\b", "telur dadar"),
]
_ING = [(re.compile(a), b) for a, b in INGGRIS]


def norm_judul(t):
    t = re.sub(r"[^a-z ]", " ", str(t).lower())
    for p, b in _ING:
        t = p.sub(b, t)
    return norm_title(t)          # aturan ejaan judul yang sama dengan saat memberi label menu


class CariResep:
    def __init__(self, korpus, ambang=0.35):
        self.k = korpus.reset_index(drop=True)
        self.k["judul_norm"] = self.k.judul.map(norm_judul)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.X = self.vec.fit_transform(self.k.judul_norm)
        loves = np.log1p(self.k.loves.fillna(0).clip(lower=0).values)
        self.pop = loves / (loves.max() or 1)
        self.ambang = ambang

    def cari(self, query, n=3):
        q = norm_judul(query)
        if not q.strip():
            return q, []
        sims = np.asarray(self.X @ self.vec.transform([q]).T.toarray()).ravel()
        skor = sims + 0.05 * self.pop                     # sedikit dorongan untuk resep yang disukai banyak orang
        hasil, dilihat = [], set()
        for i in np.argsort(-skor):
            if sims[i] < self.ambang or len(hasil) >= n:
                break
            if self.k.judul_norm[i] in dilihat:
                continue
            dilihat.add(self.k.judul_norm[i])
            hasil.append((int(i), float(sims[i])))
        return q, hasil


def render_resep(cari, query, punya=()):
    q, hasil = cari.cari(query)
    out = [f"<style>{CSS}</style><div class='kb'>"]
    if not hasil:
        dekat = difflib.get_close_matches(q, [m.lower() for m in model.menu_list], n=3, cutoff=0.4)
        out.append(f"<div class='bubble'>📖 <b>Chef:</b> Maaf, resep <b>{_e(query)}</b> tidak ditemukan di "
                   "database. Database berisi resep olahan ayam, ikan, sapi, kambing, tahu, tempe, telur, dan udang."
                   + (" Mungkin maksudmu: <b>" + _e(", ".join(dekat)) + "</b>?" if dekat else "") + "</div></div>")
        return "".join(out)
    punya = set(punya)
    out.append(f"<div class='bubble'>📖 <b>Chef:</b> Ini {len(hasil)} resep dari Cookpad yang paling cocok "
               f"dengan <b>{_e(query)}</b>." + (" Bahan bertanda ✅ sudah ada di kulkasmu." if punya else "") + "</div>")
    for no, (i, s) in enumerate(hasil):
        r = cari.k.iloc[i]
        bahan = [b.strip() for b in str(r.bahan_asli).split("--") if b.strip()]
        langkah = [l.strip() for l in str(r.langkah).split("--") if l.strip()]
        li_b, ada = [], 0
        for b in bahan:
            baku = canon_one(b)
            if baku and (baku in punya or baku in PANTRY and punya):
                ada += baku not in PANTRY
                li_b.append(f"<li>✅ {_e(b)}</li>")
            else:
                li_b.append(f"<li>{_e(b)}</li>")
        info_punya = f" · kamu sudah punya {ada} bahan" if punya else ""
        link = f"<a href='{_e(r.url)}' target='_blank'>buka di Cookpad</a>" if isinstance(r.url, str) else ""
        out.append(f"""
        <details class='card' style='margin-bottom:12px' {'open' if no == 0 else ''}>
          <summary style='cursor:pointer'><b style='font-size:17px;color:#7c2d12'>🍲 {_e(r.judul)}</b>
            <span class='small'> · ❤️ {int(r.loves) if r.loves == r.loves else 0} · relevansi {s:.2f}{info_punya} · {link}</span></summary>
          <div class='grid' style='margin-top:10px'>
            <div><b>🛒 Bahan</b><ul>{''.join(li_b)}</ul></div>
            <div><b>👩‍🍳 Cara membuat</b><ol style='padding-left:20px'>{''.join(f'<li>{_e(l)}</li>' for l in langkah)}</ol></div>
          </div>
        </details>""")
    out.append("<div class='etika'>Resep ditampilkan apa adanya dari Cookpad Indonesia (dataset Kaggle). "
               "Takaran dan kebersihan tetap perlu dinilai sendiri.</div></div>")
    return "".join(out)

cari_resep = CariResep(korpus)

UJI_CARI = [
    ("Normal", "Rendang", ["rendang"]),
    ("Normal", "gulai", ["gulai"]),
    ("Normal", "Orek Tempe", ["tempe", "orek"]),
    ("Normal", "sop iga", ["sup", "iga"]),
    ("Menantang", "Aym Kcap Pdas", ["ayam", "kecap"]),
    ("Menantang", "kecap ayam", ["ayam", "kecap"]),
    ("Menantang", "###Tempe!!! @Bacem??", ["tempe", "bacem"]),
    ("Menantang", "Fried Chicken", ["ayam", "goreng"]),
    ("Menantang", "rendan", ["rendang"]),
    ("Menantang", "klepon", None),            # di luar dataset: seharusnya tidak ditemukan
]


def jalankan_uji_cari(cari, data=UJI_CARI):
    rows = []
    for no, (kondisi, q, kunci) in enumerate(data, 1):
        _, hasil = cari.cari(q)
        top = cari.k.judul[hasil[0][0]] if hasil else "(tidak ditemukan)"
        jn = cari.k.judul_norm[hasil[0][0]].split() if hasil else []
        benar = (not hasil) if kunci is None else bool(hasil) and all(k in jn for k in kunci)
        rows.append({"no": no, "kondisi": kondisi, "query": q,
                     "harapan": "tidak ditemukan" if kunci is None else " + ".join(kunci),
                     "hasil_peringkat_1": top, "hasil": "BENAR" if benar else "SALAH"})
    return pd.DataFrame(rows)

import random

PROTEIN_SEMUA = {"ayam", "daging sapi", "daging sapi cincang", "daging kambing", "iga sapi", "ikan", "ikan tongkol",
                 "ikan teri", "ikan sarden kaleng", "ikan asin", "udang", "cumi", "telur", "tahu", "tempe",
                 "bakso", "sosis", "kornet", "ati ayam", "oncom"}
PROTEIN_GORENG = {"ayam", "ikan", "udang", "cumi", "tahu", "tempe", "bakso", "sosis", "oncom", "ikan tongkol"}
PROTEIN_PANGGANG = {"ayam", "ikan", "udang", "cumi", "tahu", "tempe", "daging sapi", "ikan tongkol", "bakso", "sosis"}
PROTEIN_LUNAK = {"ayam", "ikan", "udang", "tahu", "tempe", "telur", "daging sapi", "ikan tongkol", "bakso", "sosis"}
PROTEIN_SEGAR = {"ayam", "ikan", "udang", "cumi", "ikan tongkol"}
PROTEIN_ISI = {"ayam", "tahu", "tempe", "ikan tongkol", "ikan sarden kaleng", "kornet", "daging sapi cincang",
               "ikan teri", "sosis"}
PROTEIN_TUMIS = {"ayam", "udang", "tahu", "tempe", "ikan", "telur", "daging sapi", "bakso", "sosis", "cumi"}
PELENGKAP = {"sosis", "ayam", "kornet", "bakso", "udang", "jamur", "tempe", "tahu"}
SAYUR = {"kangkung", "kol", "sawi", "wortel", "tauge", "tomat", "terong", "buncis", "jamur", "brokoli", "bayam",
         "jagung", "kacang panjang", "labu siam", "kembang kol", "paprika", "timun", "daun bawang", "seledri",
         "pare", "kacang polong"}
SAYUR_ASAM = {"tomat", "paprika", "timun", "wortel", "nanas", "bawang bombay", "kol"}
SAYUR_KRIM = {"jagung", "brokoli", "wortel", "kentang", "bayam", "jamur", "kembang kol", "kacang polong", "labu siam"}
TEPUNG = ("tepung terigu", "tepung bumbu", "tepung beras", "tepung maizena", "tepung tapioka")

# Tiap templat: nama, slot wajib (peran -> himpunan bahan), wajib lain (tiap item = alternatif),
# opsional (menambah skor jika ada), slot opsional, waktu (menit), langkah, dan catatan rasa.
# Langkah berbentuk (syarat, teks): jika syarat berisi nama slot opsional, langkah hanya tampil jika slot terisi.
TEMPLAT = [
    dict(id="kriuk", nama="{P} Kriuk Saus Madu-Cabai", slot={"P": PROTEIN_GORENG},
         wajib=[TEPUNG, ("saus sambal", "cabai rawit", "cabai merah")], opsi=["madu", "bawang putih", "wijen sangrai"],
         menit=25, catatan="Gurih-manis-pedas ala fried chicken Korea, tetapi memakai bahan dapur rumahan.",
         langkah=[(None, "Potong {p} seukuran sekali suap, lumuri garam dan merica, diamkan 10 menit."),
                  (None, "Balur dengan {w0}, lalu goreng di minyak panas sampai kering dan kriuk. Tiriskan."),
                  (None, "Tumis bawang putih cincang, masukkan {w1} dan 1 sdm madu atau gula, tambahkan sedikit air sampai mengental."),
                  (None, "Masukkan {p} kriuk, aduk cepat 30 detik agar terbalut saus, taburi wijen jika ada.")]),
    dict(id="foil", nama="{P} Panggang Foil Kecap-Jahe", slot={"P": PROTEIN_PANGGANG},
         wajib=[("kecap manis",)], opsi=["jahe", "bawang putih", "daun bawang", "jeruk nipis"],
         menit=30, catatan="Dimasak tertutup sehingga bumbu meresap dan nyaris tanpa minyak.",
         langkah=[(None, "Campur {w0}, jahe geprek, bawang putih cincang, sedikit lada dan garam."),
                  (None, "Lumuri {p} dengan bumbu, diamkan 15 menit."),
                  (None, "Bungkus dengan daun pisang atau foil, panggang di teflon tertutup api kecil 15-20 menit (atau oven 200 °C)."),
                  (None, "Buka bungkusan, peras jeruk nipis bila ada, sajikan selagi hangat.")]),
    dict(id="gulung", nama="Telur Gulung Isi {S}", slot={"S": SAYUR, "T": {"telur"}},
         wajib=[], opsi=["keju", "daun bawang", "sosis", "bawang putih"],
         menit=15, catatan="Omelet gulung ala Jepang dengan isian sayur yang ada di kulkas.",
         langkah=[(None, "Cincang halus {s}, tumis sebentar dengan bawang putih sampai layu, dinginkan."),
                  (None, "Kocok {t} dengan garam dan merica, campur dengan {s}."),
                  (None, "Tuang tipis ke wajan datar berminyak, gulung saat setengah matang, tuang lagi dan gulung berlapis."),
                  (None, "Iris tebal dan sajikan dengan saus sambal atau kecap.")]),
    dict(id="kari", nama="Kari Santan Kilat {P} & {S}", slot={"P": PROTEIN_LUNAK, "S": SAYUR},
         wajib=[("santan",), ("bumbu kari", "kunyit", "jahe", "serai")], opsi=["serai", "daun jeruk", "cabai rawit", "bawang putih"],
         menit=25, catatan="Kuah kari ringan yang jadi dalam satu panci.",
         langkah=[(None, "Tumis bawang putih dan {w1} sampai harum."),
                  (None, "Masukkan {p}, aduk sampai berubah warna."),
                  (None, "Tuang {w0} dan sedikit air, masak api kecil sambil sesekali diaduk agar santan tidak pecah."),
                  (None, "Masukkan {s}, masak sampai empuk. Koreksi rasa dengan garam dan gula.")]),
    dict(id="carbonara", nama="Mie Carbonara ala Nusantara", slot={"K": {"mie"}, "T": {"telur"}},
         wajib=[("keju", "susu", "mentega")], opsi=["lada hitam", "bawang putih", "bawang bombay"],
         slot_opsi={"X": PELENGKAP}, menit=15,
         catatan="Saus telur-keju tanpa krim; rasa gurih creamy dengan bahan murah.",
         langkah=[(None, "Rebus {k} sampai matang, sisakan 3 sdm air rebusannya."),
                  ("X", "Tumis bawang putih dengan {x} sampai harum dan berwarna."),
                  (None, "Kocok {t} bersama {w0} (parut atau cincang) dan banyak lada hitam."),
                  (None, "Matikan api, campur mie panas dengan kocokan telur sambil diaduk cepat; tambah air rebusan agar licin."),
                  (None, "Sajikan segera sebelum telur menggumpal.")]),
    dict(id="tim", nama="Nasi Tim {P} Jahe", slot={"K": {"nasi"}, "P": {"ayam", "ikan", "tahu", "tempe", "telur", "udang"}},
         wajib=[("jahe",)], opsi=["jamur", "kecap asin", "daun bawang", "minyak wijen"],
         menit=30, catatan="Hidangan kukus yang lembut dan hangat, cocok untuk perut kurang fit.",
         langkah=[(None, "Iris kecil {p}, marinasi dengan {w0} iris, kecap dan sedikit merica."),
                  (None, "Letakkan {k} di mangkuk tahan panas, susun {p} di atasnya."),
                  (None, "Kukus 15-20 menit sampai matang dan bumbu meresap."),
                  (None, "Taburi daun bawang bila ada, sajikan hangat.")]),
    dict(id="supkrim", nama="Sup Krim {S} Gurih", slot={"S": SAYUR_KRIM},
         wajib=[("susu", "santan"), ("kentang", "tepung terigu", "tepung maizena")],
         opsi=["bawang bombay", "keju", "sosis", "mentega"], menit=25,
         catatan="Kekentalan dari kentang atau tepung, bukan dari krim mahal.",
         langkah=[(None, "Tumis bawang bombay atau bawang putih dengan mentega sampai harum."),
                  (None, "Masukkan {s} dan {w1}, tambah air secukupnya, rebus sampai empuk."),
                  (None, "Haluskan dengan blender atau tumbukan, kembalikan ke panci."),
                  (None, "Tuang {w0}, masak api kecil 5 menit. Bumbui garam dan lada. Sajikan dengan keju parut bila ada.")]),
    dict(id="perkedel", nama="Perkedel Kentang Isi {P}", slot={"K": {"kentang"}, "P": PROTEIN_ISI},
         wajib=[("telur",)], opsi=["keju", "seledri", "daun bawang", "tepung panir"], menit=35,
         catatan="Perkedel biasa, tetapi di dalamnya ada kejutan isian.",
         langkah=[(None, "Rebus {k} sampai empuk, kupas, haluskan selagi panas, campur garam, lada, dan seledri bila ada."),
                  (None, "Tumis {p} (cincang atau suwir) dengan bawang putih sebagai isian, dinginkan."),
                  (None, "Pipihkan adonan, isi dengan {p}, tutup dan bulatkan."),
                  (None, "Celup ke kocokan {w0}, goreng sampai keemasan.")]),
    dict(id="asam", nama="Tumis Asam Manis {P} & {S}", slot={"P": PROTEIN_TUMIS, "S": SAYUR_ASAM},
         wajib=[("saus tomat", "tomat")], opsi=["nanas", "bawang bombay", "cuka", "saus sambal"], menit=20,
         catatan="Rasa asam manis seperti sweet and sour, dengan bahan sederhana.",
         langkah=[(None, "Potong {p} dan {s} bentuk dadu, goreng atau tumis {p} sampai matang."),
                  (None, "Tumis bawang bombay atau bawang putih, masukkan {w0} dan sedikit air."),
                  (None, "Bumbui gula, garam, dan sedikit cuka bila ada sampai seimbang asam-manisnya."),
                  (None, "Masukkan {p} dan {s}, aduk 2 menit agar tetap renyah.")]),
    dict(id="martabak", nama="Martabak Mini Isi {S} & Telur", slot={"S": SAYUR, "T": {"telur"}},
         wajib=[("tepung terigu",)], opsi=["daun bawang", "daging sapi cincang", "kornet", "kulit lumpia"], menit=25,
         catatan="Versi tanpa kulit khusus: adonan encer dibuat tipis seperti dadar.",
         langkah=[(None, "Campur {w0} dengan air dan sedikit garam jadi adonan encer."),
                  (None, "Tumis {s} cincang dengan bawang putih, campur dengan {t} kocok."),
                  (None, "Dadar adonan tipis di wajan, letakkan isian di tengah, lipat persegi."),
                  (None, "Panggang kedua sisi sampai kecokelatan. Sajikan dengan cabai atau cuka.")]),
    dict(id="mentega", nama="Nasi Goreng {P} Mentega-Lada Hitam", slot={"K": {"nasi"}, "P": PROTEIN_TUMIS},
         wajib=[("mentega",)], opsi=["lada hitam", "bawang putih", "kecap asin", "daun bawang"], menit=15,
         catatan="Nasi goreng ala restoran Jepang-Barat: harum mentega dan pedas lada.",
         langkah=[(None, "Lelehkan {w0}, tumis bawang putih sampai harum."),
                  (None, "Masukkan {p} (potong kecil), tumis sampai matang."),
                  (None, "Masukkan {k}, aduk api besar, tambahkan kecap asin atau garam dan banyak lada hitam."),
                  (None, "Taburi daun bawang, sajikan panas.")]),
    dict(id="salad", nama="Salad Hangat {S} Dressing Wijen-Kecap", slot={"S": SAYUR},
         wajib=[("kecap manis", "kecap asin"), ("minyak wijen", "wijen sangrai", "jeruk nipis")],
         opsi=["tauge", "timun", "tomat", "telur", "tahu"], menit=15,
         catatan="Sayur hanya direbus sebentar sehingga rasa manisnya keluar; dressing menyatukan semuanya.",
         langkah=[(None, "Rebus {s} sebentar (1-2 menit) agar tetap renyah, tiriskan, dinginkan dalam air es."),
                  (None, "Campur {w0}, {w1}, sedikit gula dan bawang putih parut jadi dressing."),
                  (None, "Tata {s} di piring, siram dressing, tambahkan telur rebus atau tahu goreng jika ada.")]),
    dict(id="toast", nama="Toast Gurih Telur Keju", slot={"K": {"roti"}, "T": {"telur"}},
         wajib=[], opsi=["keju", "sosis", "mayones", "daun bawang"], slot_opsi={"X": {"sosis", "kornet", "ayam"}},
         menit=10, catatan="Sarapan cepat: roti dipanggang bersama telur di atasnya.",
         langkah=[(None, "Panggang {k} di wajan dengan sedikit mentega atau minyak sampai garing."),
                  ("X", "Tumis {x} cincang sebentar sebagai isian."),
                  (None, "Letakkan {t} dadar tipis atau ceplok di atas roti, taburi keju bila ada."),
                  (None, "Tutup wajan 1 menit agar keju meleleh, sajikan.")]),
    dict(id="segar", nama="{P} Pedas Segar Jeruk Nipis-Kemangi", slot={"P": PROTEIN_SEGAR},
         wajib=[("jeruk nipis",), ("cabai rawit", "cabai merah")], opsi=["daun kemangi", "serai", "bawang merah", "tomat"],
         menit=25, catatan="Rasa segar asam-pedas ala sambal dabu-dabu.",
         langkah=[(None, "Bakar atau goreng {p} sampai matang, sisihkan."),
                  (None, "Iris {w1}, bawang merah, dan tomat; campur dengan {w0}, garam, dan sedikit minyak panas."),
                  (None, "Tuang sambal segar di atas {p} sesaat sebelum disajikan agar rasanya tetap hidup.")]),
    dict(id="soun", nama="Soun Tumis {S} & {P}", slot={"K": {"soun"}, "S": SAYUR, "P": PROTEIN_TUMIS},
         wajib=[("saus tiram", "kecap asin", "kecap manis")], opsi=["bawang putih", "daun bawang", "telur"], menit=15,
         catatan="Soun cepat matang, cocok jika hanya ada sedikit bahan.",
         langkah=[(None, "Rendam {k} dalam air hangat sampai lunak, tiriskan."),
                  (None, "Tumis bawang putih, masukkan {p} sampai matang, lalu {s}."),
                  (None, "Masukkan {k} dan {w0}, aduk rata, tambahkan sedikit air."),
                  (None, "Masak sampai bumbu meresap dan air menyusut.")]),
    dict(id="tumis", nama="Tumis Pedas {P} & {S}", slot={"P": PROTEIN_SEMUA, "S": SAYUR},
         wajib=[], opsi=["cabai merah", "cabai rawit", "bawang putih", "kecap manis", "saus tiram"], menit=15,
         catatan="Tumisan serba bisa untuk kombinasi bahan yang tidak lazim.",
         langkah=[(None, "Iris tipis {p} dan potong {s} seukuran sekali suap."),
                  (None, "Tumis bawang putih dan cabai sampai harum, masukkan {p} sampai berubah warna."),
                  (None, "Masukkan {s}, bumbui garam, sedikit gula, dan kecap atau saus tiram bila ada."),
                  (None, "Masak api besar 2-3 menit agar sayur tetap renyah.")]),
    dict(id="kering", nama="Kering {P} Pedas Manis",
         slot={"P": {"tempe", "ikan teri", "tahu", "kornet", "ikan asin", "oncom", "ikan sarden kaleng", "ayam"}},
         wajib=[("kecap manis", "gula merah")], opsi=["cabai merah", "cabai rawit", "lengkuas", "daun salam", "bawang putih"],
         menit=20, catatan="Digoreng kering dulu, baru dicampur bumbu, sehingga awet dan renyah.",
         langkah=[(None, "Potong {p} kecil-kecil atau korek api, goreng sampai kering dan renyah, tiriskan."),
                  (None, "Tumis bawang, cabai, dan daun salam sampai harum, tambahkan {w0} dan sedikit air."),
                  (None, "Masukkan {p} kering, aduk sampai bumbu menyusut dan menempel."),
                  (None, "Dinginkan sebentar sebelum disajikan agar makin renyah.")]),
    dict(id="telurcabai", nama="Telur Dadar Padat Cabai-Daun Bawang", slot={"T": {"telur"}},
         wajib=[], opsi=["cabai rawit", "cabai merah", "daun bawang", "tomat", "keju"], menit=10,
         catatan="Dadar tebal seperti tortilla, diiris segitiga; cukup dengan telur dan cabai.",
         langkah=[(None, "Kocok {t} dengan garam, merica, cabai dan daun bawang iris bila ada."),
                  (None, "Tuang ke wajan kecil berminyak, masak api kecil tertutup sampai bagian atas hampir kering."),
                  (None, "Balik dengan bantuan piring, masak 1 menit, lalu iris segitiga.")]),
    dict(id="lalap", nama="Lalap {S} Sambal Terasi Bakar", slot={"S": SAYUR},
         wajib=[("cabai rawit", "cabai merah")], opsi=["terasi", "tomat", "jeruk nipis", "bawang merah"], menit=15,
         catatan="Sayur direbus sebentar, disantap dengan sambal terasi yang dibakar dulu agar harum.",
         langkah=[(None, "Rebus {s} sebentar sampai hijau dan masih renyah, tiriskan."),
                  (None, "Bakar sebentar {w0}, terasi, dan tomat bila ada, lalu ulek kasar dengan garam dan gula."),
                  (None, "Peras jeruk nipis bila ada, sajikan {s} dengan sambal.")]),
]


def kreasi(bahan, n=4, seed=None, bumbu_dasar=True):
    """Menyusun ide masakan baru dari aturan kombinasi (BUKAN dari dataset). Mengembalikan daftar dict."""
    import itertools
    rnd = random.Random(seed)
    bahan = [b for b in bahan if b not in PANTRY]
    punya = set(bahan) | (BUMBU_DASAR if bumbu_dasar else set()) | PANTRY
    inti = [b for b in bahan if b not in BUMBU_DASAR] or bahan
    if not inti:
        return []
    kandidat = []
    for t in TEMPLAT:
        pilihan = [[b for b in bahan if b in himp] for himp in t["slot"].values()]
        if any(not p for p in pilihan):
            continue
        for kombinasi in itertools.islice(itertools.product(*pilihan), 12):
            isi = dict(zip(t["slot"].keys(), kombinasi))
            if len(set(isi.values())) < len(isi):
                continue
            terpakai, beli, f = set(isi.values()), [], {}
            for i, alt in enumerate(t["wajib"]):
                ada = [a for a in alt if a in punya]
                if ada:
                    f[f"w{i}"] = ada[0]
                    terpakai.add(ada[0])
                else:
                    f[f"w{i}"] = alt[0]
                    beli.append(alt[0])
            if len(beli) > 1:          # paling banyak 1 bahan yang harus dibeli
                continue
            opsi_ada = [o for o in t.get("opsi", []) if o in punya]
            terpakai |= set(opsi_ada)
            x = None
            for nama_slot, himp in t.get("slot_opsi", {}).items():
                c = [b for b in bahan if b in himp and b not in isi.values()]
                if c:
                    x = c[0]
                    terpakai.add(x)
            user_dipakai = len(set(inti) & terpakai) / len(inti)
            skor = user_dipakai + 0.08 * len(opsi_ada) - 0.35 * len(beli) + rnd.random() * 0.12
            f.update({k.lower(): v for k, v in isi.items()})
            f.update({"x": x or ""})
            nama = t["nama"].format(**{k: v.title() for k, v in isi.items()})
            langkah = [tk.format(**f) for syarat, tk in t["langkah"] if syarat is None or (syarat == "X" and x)]
            kandidat.append(dict(id=t["id"], nama=nama, skor=skor, menit=t["menit"], catatan=t["catatan"],
                                 pakai=sorted(set(inti) & terpakai), beli=beli, opsi_ada=opsi_ada, langkah=langkah))
    kandidat.sort(key=lambda d: -d["skor"])
    hasil, dipakai = [], set()
    for d in kandidat:
        if d["id"] in dipakai or d["nama"] in {h["nama"] for h in hasil}:
            continue
        dipakai.add(d["id"])
        hasil.append(d)
        if len(hasil) >= n:
            break
    return hasil


def teks_kreasi(bahan, n=4, seed=0):
    hasil = kreasi(bahan, n=n, seed=seed)
    kepala = ("⚠️ KREASI EKSTREM: SARAN DI LUAR DATASET. Ide ini disusun AI dari aturan kombinasi bahan, bukan dari "
              "resep mana pun di dataset. Belum diuji rasa maupun keamanannya.")
    if not hasil:
        return kepala + "\n\nBelum ada ide kreasi untuk bahan tersebut. Coba tambah protein, sayur, atau karbo."
    out = []
    for d in hasil:
        out.append(f"🧪 {d['nama']} (± {d['menit']} menit)\n   Memakai: {', '.join(d['pakai'])}"
                   + (f"\n   Perlu beli: {', '.join(d['beli'])}" if d["beli"] else "")
                   + "\n   " + "\n   ".join(f"{i + 1}. {s}" for i, s in enumerate(d["langkah"]))
                   + f"\n   💡 {d['catatan']}")
    return kepala + "\n\n" + "\n\n".join(out)




def cari_dari_bahan(input_bahan, n=3):
    # Inti rekomendasi yang mengembalikan DATA (bukan teks), supaya bisa diuji dengan benar.
    # Hasil: (bahan dikenali, catatan koreksi, daftar menu). Daftar kosong = tidak ditemukan.
    bahan, catatan = baca_kulkas(input_bahan)
    koreksi = [f"{a} → {b}" for a, b, cara in catatan if b and cara == "koreksi ejaan"]
    if not bahan:
        return bahan, koreksi, []
    return bahan, koreksi, model.rekomendasi(bahan, n=n)


def rekomendasi_dari_bahan(input_bahan):
    bahan, koreksi, hasil = cari_dari_bahan(input_bahan)
    if not bahan:
        return ("Bahan tidak ditemukan di dalam database resep. Pastikan yang diketik adalah bahan makanan, "
                "misalnya: ayam, telur, tahu, tempe, udang.")
    kepala = f"🔎 Bahan dikenali: {', '.join(bahan)}"
    if koreksi:
        kepala += f"\n✏️ Koreksi ejaan: {', '.join(koreksi)}"
    if not hasil:
        return kepala + "\n\nBelum ada menu yang cocok dengan bahan tersebut."
    keluaran = []
    for r in hasil:
        m = r["menu"]
        punya = [b for b, st, _ in r["detail"] if st == "punya"]
        ganti = [f"{b} (pengganti: {a})" for b, st, a in r["detail"] if st == "pengganti"]
        kurang = [b for b, st, _ in r["detail"] if st == "kurang"]
        baris = (f"🍽️ {m}  (Skor: {r['skor']:.2f} | Kemiripan resep: {r['knn']:.0%} | "
                 f"Bahan utama terpenuhi: {r['cakupan']:.0%})\n"
                 f"   ⏱️ ± {int(model.info.at[m, 'estimasi_waktu_menit'])} menit · {model.info.at[m, 'kategori']}\n"
                 f"   ✅ Sudah ada : {', '.join(punya) if punya else '-'}\n")
        if ganti:
            baris += f"   🔁 Bisa diganti: {', '.join(ganti)}\n"
        baris += f"   🛒 Kurang    : {', '.join(kurang) if kurang else '-'}\n"
        if not r["inti_ada"]:
            baris += f"   ❗ Bahan inti '{r['inti']}' belum ada\n"
        baris += f"   👨‍🍳 Bisikan Chef: {model.info.at[m, 'bisikan_chef']}"
        keluaran.append(baris)
    return kepala + "\n\n" + ("\n\n" + "-" * 50 + "\n\n").join(keluaran)


def cari_resep_masakan(query_masakan, n=2):
    q, hasil = cari_resep.cari(query_masakan, n=n)
    if not q.strip():
        return "Mohon ketik nama masakan yang ingin dicari (contoh: Rendang, Ayam Kecap, Orek Tempe)."
    if not hasil:
        return (f"Maaf, resep dengan kata kunci '{query_masakan}' tidak ditemukan di dalam database.\n"
                "(Catatan: database berisi olahan ayam, ikan, sapi, kambing, tahu, tempe, telur, dan udang.)")
    teks = []
    for i, skor in hasil:
        r = cari_resep.k.iloc[i]
        bahan = [b.strip() for b in str(r.bahan_asli).split("--") if b.strip()]
        langkah = [l.strip() for l in str(r.langkah).split("--") if l.strip()]
        teks.append(f"📖 RESEP: {r.judul} (Relevansi: {skor*100:.1f}%)\n\n🛒 Bahan-bahan:\n   - "
                    + "\n   - ".join(bahan) + "\n\n👩‍🍳 Cara Membuat:\n   "
                    + "\n   ".join(f"{k+1}. {l}" for k, l in enumerate(langkah)))
    return ("\n\n" + "=" * 55 + "\n\n").join(teks)




DATA_UJI = [
    # ---- kondisi normal: bahan jelas, ejaan baku, cukup lengkap ----
    ("Normal", "telur, daun bawang, merica, cabai rawit", ["Telur Dadar"]),
    ("Normal", "nasi putih, telur, kecap manis, cabai rawit, bawang putih", ["Nasi Goreng"]),
    ("Normal", "ayam, kecap manis, jahe, bawang putih", ["Ayam Kecap"]),
    ("Normal", "tempe, kecap manis, cabai merah, bawang merah", ["Tempe Orek", "Oseng Tempe"]),
    ("Normal", "tahu, telur, daun bawang", ["Tahu Telur", "Perkedel Tahu"]),
    ("Normal", "udang, saus tiram, cabai merah, bawang putih", ["Udang Saus Tiram"]),
    ("Normal", "ayam, santan, kemiri, serai, daun salam", ["Opor Ayam"]),
    ("Normal", "telur, cabai merah, tomat, bawang merah", ["Telur Balado"]),
    ("Normal", "daging sapi, bawang bombay, lada hitam, saus tiram", ["Sapi Lada Hitam"]),
    ("Normal", "ikan tongkol, cabai rawit, cabai merah, tomat", ["Tongkol Suwir Pedas"]),
    # ---- kondisi menantang: bahan minim, bahasa tidak baku, salah ketik, kombinasi jarang ----
    ("Menantang", "telor, cabe", ["Telur Balado", "Telur Ceplok", "Orak-Arik Telur"]),
    ("Menantang", "tempe", ["Tempe Goreng", "Tempe Orek", "Oseng Tempe", "Tempe Mendoan"]),
    ("Menantang", "ayam, kunir, sereh, daun jeruk, toge", ["Soto Ayam"]),
    ("Menantang", "tahu, baput, cabe rawit, kemangi, daun pisang, tomat", ["Pepes Tahu"]),
    ("Menantang", "kangkung, trasi, cabe", ["Tumis Kangkung Terasi"]),
    ("Menantang", "indomie, ayam, sawi, kecap", ["Mie Ayam", "Mie Goreng Jawa"]),
    ("Menantang", "udng, saos tiram, bawng putih, cabe", ["Udang Saus Tiram"]),
    ("Menantang", "sarden, tomat, jeruk nipis", ["Sarden Kaleng Tumis Pedas"]),
    ("Menantang", "tepung terigu, kol, wortel, toge", ["Bakwan Sayur Renyah"]),
    ("Menantang", "iga, wortel, kentang, seledri", ["Sup Iga Sapi"]),
]


def jalankan_uji(model, data_uji=DATA_UJI):
    latih_sets = [set(tokenizer_bahan(b)) for b in model.resep.bahan]
    baris = []
    for no, (kondisi, teks, harapan) in enumerate(data_uji, 1):
        bahan, _ = baca_kulkas(teks)
        top = [r["menu"] for r in model.rekomendasi(bahan)]
        s = set(bahan)
        jac = max((len(s & t) / len(s | t) for t in latih_sets), default=0) if s else 0
        baris.append({
            "no": no, "kondisi": kondisi, "input": teks, "dikenali_sebagai": ", ".join(bahan),
            "menu_harapan": " / ".join(harapan), "prediksi_top3": " | ".join(top),
            "peringkat_harapan": next((i + 1 for i, t in enumerate(top) if t in harapan), "-"),
            "hasil": "BENAR" if set(top) & set(harapan) else "SALAH",
            "kemiripan_maks_latih": round(jac, 2),
        })
    return pd.DataFrame(baris)


def ringkas_uji(df):
    rows = []
    for k in ["Normal", "Menantang"]:
        g = df[df.kondisi == k]
        b = int((g.hasil == "BENAR").sum())
        rows.append({"kondisi": k, "jumlah": len(g), "benar": b, "salah": len(g) - b,
                     "akurasi": f"{b / len(g):.0%}"})
    b = int((df.hasil == "BENAR").sum())
    rows.append({"kondisi": "Total", "jumlah": len(df), "benar": b, "salah": len(df) - b,
                 "akurasi": f"{b / len(df):.0%}"})
    return pd.DataFrame(rows)

hasil_uji = jalankan_uji(model)

def validasi(resep, info):
    latih = resep[resep.split == "latih"]
    val = resep[resep.split == "validasi"].reset_index(drop=True)
    m = KulkasBicara(latih, info)
    top1 = top3 = 0
    salah = collections.Counter()
    for _, r in val.iterrows():
        top = [h["menu"] for h in m.rekomendasi(tokenizer_bahan(r.bahan), bumbu_dasar=False)]
        top1 += bool(top) and top[0] == r.menu
        top3 += r.menu in top
        if r.menu not in top:
            salah[(r.menu, top[0] if top else "-")] += 1
    ringkas = pd.DataFrame([{"jumlah_resep_validasi": len(val), "jumlah_menu": val.menu.nunique(),
                             "akurasi_top1": f"{top1 / len(val):.1%}",
                             "akurasi_top3": f"{top3 / len(val):.1%}"}])
    tertukar = pd.DataFrame([{"menu_asli": a, "ditebak_sebagai": b, "jumlah": n}
                             for (a, b), n in salah.most_common(10)])
    return ringkas, tertukar

ringkas_val = None

import random, datetime

# langkah memasak diambil dari resep Cookpad asli (Kaggle) yang sama dengan resep contoh di dataset
LANGKAH = {(r.judul, r.bahan_asli): r.langkah for r in korpus.itertuples()}
import json, threading

# Statistik pemakaian sederhana (gratis): hanya JUMLAH, tanpa menyimpan isi kulkas atau teks pengguna.
# Catatan: di Hugging Face gratis, angka kembali ke 0 jika Space restart (penyimpanan permanen berbayar).
BERKAS_STAT = "statistik_pemakaian.json"
PEMAKAIAN = {"rekomendasi": 0, "ayo_masak": 0, "cari_resep": 0, "kreasi": 0}
try:
    PEMAKAIAN.update(json.load(open(BERKAS_STAT)))
except Exception:
    pass
_KUNCI = threading.Lock()


def catat(kunci):
    with _KUNCI:
        PEMAKAIAN[kunci] = PEMAKAIAN.get(kunci, 0) + 1
        try:
            json.dump(PEMAKAIAN, open(BERKAS_STAT, "w"))
        except Exception:
            pass


def html_statistik():
    p = PEMAKAIAN
    return ("<div class='kb-kecil'>📊 Statistik pemakaian sejak aplikasi dijalankan (hanya jumlah, tanpa isi masukan)</div><div>"
            f"<span class='kb-stat'><b>{p['rekomendasi']}</b>rekomendasi</span>"
            f"<span class='kb-stat'><b>{p['ayo_masak']}</b>Ayo masak</span>"
            f"<span class='kb-stat'><b>{p['cari_resep']}</b>cari resep</span>"
            f"<span class='kb-stat'><b>{p['kreasi']}</b>kreasi ekstrem</span></div>")


MEDALI = ["🥇", "🥈", "🥉"]
WAKTU = {"Semua": None, "≤ 15 menit (buru-buru)": 15, "≤ 30 menit": 30, "≤ 60 menit": 60}
BAHAN_KLIK = [("🥚 telur", "telur"), ("🍗 ayam", "ayam"), ("🟫 tempe", "tempe"), ("⬜ tahu", "tahu"),
              ("🦐 udang", "udang"), ("🐟 ikan", "ikan"), ("🥩 daging sapi", "daging sapi"), ("🍚 nasi", "nasi"),
              ("🍜 mie", "mie"), ("🥔 kentang", "kentang"), ("🥕 wortel", "wortel"), ("🥬 sawi", "sawi"),
              ("🌿 kangkung", "kangkung"), ("🥬 kol", "kol"), ("🌱 tauge", "tauge"), ("🍅 tomat", "tomat"),
              ("🌶️ cabai merah", "cabai merah"), ("🔥 cabai rawit", "cabai rawit"),
              ("🧅 bawang bombay", "bawang bombay"), ("🫚 jahe", "jahe"), ("🥥 santan", "santan"),
              ("🍶 kecap manis", "kecap manis"), ("🦪 saus tiram", "saus tiram"), ("🌾 tepung terigu", "tepung terigu")]


def _e(s):
    return html.escape(str(s))


def pisah(teks, pemisah="--"):
    teks = str(teks)
    sep = pemisah if pemisah in teks else ","
    return [x.strip() for x in teks.split(sep) if x.strip()]


def ambil_resep_menu(menu, contoh=None):
    """Cari resep lengkap (bahan + langkah) untuk sebuah menu. Utamakan resep contoh yang paling mirip
    dengan isi kulkas; jika tidak punya langkah, coba resep lain milik menu itu, lalu cari berdasarkan judul."""
    idx = ([contoh] if contoh is not None else []) + \
          list(model.resep.iloc[model.idx_menu[menu]].sort_values("loves", ascending=False).index)
    for i in idx:
        r = model.resep.iloc[i]
        langkah = pisah(LANGKAH.get((r.judul_asli, r.bahan_asli), ""))
        if len(langkah) >= 2:
            return dict(judul=r.judul_asli, bahan=pisah(r.bahan_asli), langkah=langkah,
                        url=r.url if isinstance(r.url, str) else "")
    _, hasil = cari_resep.cari(menu, n=1)
    if hasil:
        r = cari_resep.k.iloc[hasil[0][0]]
        return dict(judul=r.judul, bahan=pisah(r.bahan_asli), langkah=pisah(r.langkah),
                    url=r.url if isinstance(r.url, str) else "")
    return None


CSS = """
#topbar {align-items:center; gap:8px;}
#burger {font-size:26px; max-width:64px; min-width:56px;}
.app-judul {font-size:22px; font-weight:800;}
.kb-card {background:var(--background-fill-secondary); border:1px solid var(--border-color-primary);
          border-radius:16px; padding:14px 16px; margin:10px 0;}
.kb-head {display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:6px;}
.kb-head b {font-size:19px;}
.kb-pill {background:rgba(249,115,22,.18); border-radius:999px; padding:2px 10px; font-size:12.5px;}
.kb-bar {height:9px; background:rgba(128,128,128,.25); border-radius:99px; overflow:hidden; margin:4px 0 8px;}
.kb-bar i {display:block; height:100%; background:linear-gradient(90deg,#f59e0b,#22c55e);}
.kb-tag {display:inline-block; padding:2px 10px; border-radius:999px; margin:2px 4px 2px 0; font-size:13px;}
.kb-ok {background:rgba(34,197,94,.22);} .kb-alt {background:rgba(99,102,241,.25);}
.kb-no {background:rgba(239,68,68,.25);}
.kb-tip {border-left:4px solid #ea580c; background:rgba(234,88,12,.12); padding:8px 10px;
         border-radius:6px; font-size:14px; margin-top:8px;}
.kb-warn {background:rgba(239,68,68,.2); border-radius:8px; padding:4px 8px; font-size:13px;
          display:inline-block; margin:4px 0; font-weight:600;}
.kb-darurat {border:2px dashed #ef4444; border-radius:14px; padding:12px 16px; margin:10px 0;}
.kb-beli {border:1px solid #22c55e; border-radius:14px; padding:10px 14px; margin:10px 0;}
.kb-stat {display:inline-block; min-width:140px; text-align:center; margin:6px; padding:12px 16px;
          border-radius:14px; background:var(--background-fill-secondary);
          border:1px solid var(--border-color-primary);}
.kb-stat b {display:block; font-size:26px;}
.kb-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:14px;}
.kb-cek {display:block; margin:6px 0; cursor:pointer; line-height:1.5;}
.kb-cek input {margin-right:8px; transform:scale(1.25);}
.kb-cek input:checked + span {text-decoration:line-through; opacity:.55;}
.kb-no-step {display:inline-block; background:#ea580c; color:#fff; border-radius:50%; width:24px; height:24px;
             text-align:center; line-height:24px; font-size:13px; margin-right:6px; font-weight:700;}
.kb-kecil {font-size:12.5px; opacity:.8;}
.kb-ekstrem {border:2px dashed #a855f7; background:rgba(168,85,247,.12); border-radius:14px; padding:12px 16px; margin:10px 0;}
.kb-kreasi {border-left:6px solid #a855f7;}
.kb-ekstrem-pill {background:rgba(168,85,247,.3);}
"""


def html_kartu_menu(no, r):
    m = r["menu"]
    punya = [b for b, st, _ in r["detail"] if st == "punya"]
    ganti = [f"{b} ← {a}" for b, st, a in r["detail"] if st == "pengganti"]
    kurang = [b for b, st, _ in r["detail"] if st == "kurang"]
    tags = "".join(f"<span class='kb-tag kb-ok'>✅ {_e(b)}</span>" for b in punya)
    tags += "".join(f"<span class='kb-tag kb-alt'>🔁 {_e(b)}</span>" for b in ganti)
    tags += "".join(f"<span class='kb-tag kb-no'>🛒 {_e(b)}</span>" for b in kurang)
    if r.get("diselamatkan"):
        tags = f"<span class='kb-tag kb-alt'>🕒 Selamatkan: {_e(', '.join(r['diselamatkan']))}</span>" + tags
    warn = "" if r["inti_ada"] else f"<div class='kb-warn'>❗ Bahan inti “{_e(r['inti'])}” belum ada</div>"
    return f"""<div class='kb-card'>
      <div class='kb-head'><span style='font-size:24px'>{MEDALI[no]}</span><b>{_e(m)}</b>
        <span class='kb-pill'>{_e(model.info.at[m, 'kategori'])}</span>
        <span class='kb-pill'>⏱ ± {int(model.info.at[m, 'estimasi_waktu_menit'])} menit</span></div>
      <div class='kb-kecil'>Bahan utama terpenuhi {r['cakupan']:.0%} · kemiripan dengan resep {r['knn']:.0%} · skor {r['skor']:.2f}</div>
      <div class='kb-bar'><i style='width:{max(5, r['cakupan'] * 100):.0f}%'></i></div>
      {tags}{warn}
      <div class='kb-tip'>👨‍🍳 <b>Bisikan Chef:</b> {_e(model.info.at[m, 'bisikan_chef'])}</div></div>"""


def html_kartu_resep(r, punya=(), judul_menu=None, langkah_centang=True):
    """Kartu resep lengkap: bahan (✅ jika sudah ada) + langkah memasak yang bisa dicentang."""
    punya = set(punya)
    li = []
    for b in r["bahan"]:
        baku = canon_one(b)
        ada = bool(baku) and (baku in punya or (baku in PANTRY and punya))
        li.append(f"<div class='kb-cek'>{'✅' if ada else '⬜'} {_e(b)}</div>")
    st = "".join(f"<label class='kb-cek'><input type='checkbox'><span><span class='kb-no-step'>{k + 1}</span>"
                 f"{_e(s)}</span></label>" for k, s in enumerate(r["langkah"]))
    link = f" · <a href='{_e(r['url'])}' target='_blank'>buka di Cookpad</a>" if r.get("url") else ""
    kepala = f"<h2 style='margin:0'>{_e(judul_menu)}</h2>" if judul_menu else ""
    return f"""<div class='kb-card'>{kepala}
      <div class='kb-kecil'>Resep Cookpad: {_e(r['judul'])}{link}</div>
      <div class='kb-grid' style='margin-top:10px'>
        <div><b>🛒 Bahan</b> <span class='kb-kecil'>(✅ = sudah ada di kulkasmu)</span><div>{''.join(li)}</div></div>
        <div><b>👩‍🍳 Cara memasak</b> <span class='kb-kecil'>(centang tiap langkah yang selesai)</span><div>{st}</div></div>
      </div></div>"""


def html_masak(menu, contoh=None, punya=()):
    r = ambil_resep_menu(menu, contoh)
    if r is None:
        return f"<div class='kb-card'>Maaf, langkah memasak untuk <b>{_e(menu)}</b> belum tersedia.</div>"
    jam = int(model.info.at[menu, "estimasi_waktu_menit"])
    return (f"<div class='kb-kecil'>⏱ ± {jam} menit · {_e(model.info.at[menu, 'kategori'])}</div>"
            + html_kartu_resep(r, punya, judul_menu=f"👩‍🍳 Ayo masak: {menu}")
            + f"<div class='kb-tip'>👨‍🍳 <b>Bisikan Chef:</b> {_e(model.info.at[menu, 'bisikan_chef'])}</div>"
            + "<div class='kb-kecil' style='margin-top:10px'>Resep ditampilkan apa adanya dari Cookpad Indonesia. "
              "Takaran dan tingkat kematangan tetap perlu kamu nilai sendiri.</div>")


# ---------- logika layar ----------
def proses_bahan(klik, teks, busuk_teks, waktu, dasar):
    gabung = ", ".join(list(klik or []) + ([teks] if teks else []))
    bahan, catatan = baca_kulkas(gabung)
    busuk = [b for b in baca_kulkas(busuk_teks or "")[0] if b not in PANTRY]
    for b in busuk:                         # bahan hampir busuk pasti ada di kulkas
        if b not in bahan:
            bahan.append(b)
    koreksi = [f"{a} → {z}" for a, z, cara in catatan if z and cara == "koreksi ejaan"]
    kosong = [gr.update(value="", visible=False), gr.update(visible=False)] * 3
    if not bahan:
        pesan = ("<div class='kb-darurat'>🤔 Belum ada bahan yang dikenali. Klik bahan di atas atau ketik, mis. "
                 "<i>ayam, telor, tempe, cabe</i>.</div>")
        return [pesan] + kosong + [[], []]
    catat("rekomendasi")
    maks = WAKTU.get(waktu)
    hasil = model.rekomendasi(bahan, busuk=busuk, bumbu_dasar=dasar, maks_menit=maks)
    kepala = f"<div class='kb-kecil'>🔎 Dibaca sebagai: <b>{_e(', '.join(bahan))}</b></div>"
    if koreksi:
        kepala += f"<div class='kb-kecil'>✏️ Koreksi ejaan: {_e(', '.join(koreksi))}</div>"
    if busuk:
        kepala += (f"<div class='kb-beli'>🧊 <b>{_e(', '.join(busuk))}</b> sudah minta dimasak. "
                   "Chef memprioritaskan menu yang menyelamatkannya.</div>")
    if not hasil or hasil[0]["skor"] < model.ambang:
        inti = [b for b in bahan if b not in BUMBU_DASAR] or bahan
        ide = "".join(f"<li><b>{_e(b)}</b>: {_e(DARURAT[b])}</li>" for b in inti if b in DARURAT)
        kepala += ("<div class='kb-darurat'><b>🚨 Mode Dapur Darurat</b><br>Bahanmu terlalu sedikit untuk menu "
                   "lengkap." + (f"<ul>{ide}</ul>" if ide else "") + "</div>")
    sb = model.saran_beli(bahan, busuk=busuk, bumbu_dasar=dasar, maks_menit=maks)
    if sb:
        kepala += (f"<div class='kb-beli'>🛒 <b>Saran belanja 1 bahan:</b> tambah <b>{_e(sb[0])}</b> "
                   f"→ bisa masak <b>{_e(sb[1]['menu'])}</b> (skor naik {sb[2]:.2f} → {sb[1]['skor']:.2f}).</div>")
    keluar = [kepala]
    for k in range(3):
        if k < len(hasil):
            keluar += [gr.update(value=html_kartu_menu(k, hasil[k]), visible=True),
                       gr.update(value=f"👩‍🍳 Ayo masak {hasil[k]['menu']}!", visible=True)]
        else:
            keluar += [gr.update(value="", visible=False), gr.update(visible=False)]
    punya = bahan + (sorted(BUMBU_DASAR) if dasar else [])
    return keluar + [[(h["menu"], h["contoh"]) for h in hasil], punya]


def proses_kreasi(klik, teks, busuk_teks, dasar):
    bahan = baca_kulkas(", ".join(list(klik or []) + ([teks] if teks else [])) + ", " + (busuk_teks or ""))[0]
    banner = ("<div class='kb-ekstrem'><b>🧪 SARAN KREASI EKSTREM, DI LUAR DATASET</b><br>"
              "Ide-ide ini <b>bukan</b> berasal dari resep di dataset. AI menyusunnya sendiri dari aturan kombinasi "
              "bahan dan teknik memasak, jadi <b>belum teruji rasa maupun keamanannya</b>. Takaran tidak diberikan; "
              "cicipi dan sesuaikan sendiri, dan periksa alergi.</div>")
    hasil = kreasi(bahan, n=4, seed=random.randint(0, 10**6), bumbu_dasar=dasar)
    catat("kreasi")
    if not bahan or not hasil:
        return banner + "<div class='kb-card'>Belum ada ide kreasi. Tambahkan protein, sayur, atau karbo (mis. telur, mie, tahu, kangkung).</div>"
    kartu = []
    for d in hasil:
        beli = f"<span class='kb-tag kb-no'>🛒 perlu beli: {_e(', '.join(d['beli']))}</span>" if d["beli"] else ""
        kartu.append(f"""<div class='kb-card kb-kreasi'>
          <div class='kb-head'><span style='font-size:22px'>🧪</span><b>{_e(d['nama'])}</b>
            <span class='kb-pill'>⏱ ± {d['menit']} menit</span><span class='kb-pill kb-ekstrem-pill'>kreasi ekstrem</span></div>
          <span class='kb-tag kb-ok'>✅ memakai: {_e(', '.join(d['pakai']))}</span>{beli}
          <ol style='margin:8px 0 0 18px'>{''.join(f'<li>{_e(s)}</li>' for s in d['langkah'])}</ol>
          <div class='kb-tip'>💡 {_e(d['catatan'])}</div></div>""")
    return banner + "".join(kartu) + "<div class='kb-kecil'>Klik “Kreasi lagi” untuk ide berbeda.</div>"


def proses_cari(q):
    qn, hasil = cari_resep.cari(q, n=2)
    if qn.strip():
        catat("cari_resep")
    if not qn.strip():
        return "<div class='kb-card'>Ketik nama masakan, mis. <i>rendang</i>, <i>gulai</i>, <i>orek tempe</i>.</div>"
    if not hasil:
        return (f"<div class='kb-card'>Maaf, resep <b>{_e(q)}</b> tidak ditemukan. Database berisi olahan ayam, "
                "ikan, sapi, kambing, tahu, tempe, telur, dan udang.</div>")
    out = []
    for i, s in hasil:
        r = cari_resep.k.iloc[i]
        out.append(html_kartu_resep(dict(judul=r.judul, bahan=pisah(r.bahan_asli), langkah=pisah(r.langkah),
                                         url=r.url if isinstance(r.url, str) else ""),
                                    judul_menu=f"📖 {r.judul}  ·  relevansi {s:.0%}"))
    return "".join(out)


HARI_INI = random.Random(datetime.date.today().toordinal()).sample(model.menu_list, 3)
SCREENS = ["beranda", "kulkas", "cari", "masak", "uji", "tentang"]

TENTANG = f"""
### Cara kerja
1. Ketikan dibaca dengan kamus bahan: *telor → telur*, *cabe → cabai merah/rawit/hijau*, salah ketik dikoreksi.
2. Bahan diubah menjadi vektor **TF-IDF**, lalu dibandingkan dengan {len(model.resep):,} resep berlabel menu memakai
   **cosine similarity**. Untuk tiap menu diambil **K = 3 resep terdekat (KNN)**.
3. Skor akhir = 0,7 × kemiripan KNN + 0,2 × bahan utama yang terpenuhi + 0,1 × bonus bahan hampir busuk;
   menu yang bahan intinya belum ada diturunkan peringkatnya.
4. Tombol **Ayo masak!** menampilkan langkah dari resep Cookpad asli yang paling mirip.
5. Tombol **Kreasi Ekstrem** menyusun ide baru **di luar dataset** dari 19 templat teknik memasak dan peran bahan
   (protein, karbo, sayur). Ide ini ditandai ungu dan **tidak dihitung dalam akurasi**.

### Keterbatasan
- AI hanya mengenal **{len(model.menu_list)} menu** (ayam, ikan, sapi, kambing, telur, tahu, tempe, udang, sayur, camilan).
- AI tidak tahu kesegaran bahan, takaran persis, atau alergi pengguna.
- Kreasi Ekstrem belum diuji rasa dan keamanannya; hanya menyusun kombinasi berdasarkan aturan, bukan belajar dari data.
- Data berasal dari Cookpad (bahasa tidak baku, takaran beragam), sehingga hasil bisa kurang tepat.

### Etika
Resep ditampilkan apa adanya dari Cookpad Indonesia (dataset Kaggle) dan bukan karya AI. Periksa alergi dan
kebersihan bahan sebelum memasak.
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue="orange"), css=CSS, title="Asisten Dapur") as demo:
    s_menu = gr.State([])        # menu hasil rekomendasi terakhir: [(nama menu, indeks resep contoh)]
    s_punya = gr.State([])       # bahan yang diketik pengguna
    s_nav = gr.State(False)      # apakah menu ☰ sedang terbuka

    with gr.Row(elem_id="topbar"):
        b_burger = gr.Button("☰", elem_id="burger", scale=0)
        gr.HTML("<div class='app-judul'>🍳 Asisten Dapur</div>")

    with gr.Row():
        with gr.Column(scale=1, min_width=210, visible=False) as nav:
            gr.Markdown("**Pilih layar**")
            nav_btn = {k: gr.Button(t) for k, t in [
                ("beranda", "🏠 Beranda"), ("kulkas", "🧊 Buka Kulkas"), ("cari", "📖 Cari Resep"),
                ("masak", "👩‍🍳 Ayo Masak"), ("uji", "🧪 Laboratorium Uji"), ("tentang", "ℹ️ Tentang")]}

        with gr.Column(scale=5):
            # ===== Beranda =====
            with gr.Column(visible=True) as scr_beranda:
                gr.Markdown("## 🏠 Beranda\n*Buka kulkas, sebut isinya, biar Chef yang mikir.*")
                gr.HTML(f"""<div>
                  <span class='kb-stat'><b>{len(model.menu_list)}</b>menu dikenal</span>
                  <span class='kb-stat'><b>{len(model.resep):,}</b>resep latih</span>
                  <span class='kb-stat'><b>{len(cari_resep.k):,}</b>resep untuk dicari</span>
                  <span class='kb-stat'><b>{int((hasil_uji.hasil == 'BENAR').sum())}/{len(hasil_uji)}</b>uji skenario (Top-3)</span></div>""")
                out_stat = gr.HTML(html_statistik())
                with gr.Row():
                    go_kulkas = gr.Button("🧊 Aku punya bahan, mau masak apa?", variant="primary")
                    go_cari = gr.Button("📖 Aku tahu mau masak apa", variant="secondary")
                gr.Markdown("### ⭐ Menu pilihan Chef hari ini")
                pilih_btn = []
                for m in HARI_INI:
                    gr.HTML(f"""<div class='kb-card'><div class='kb-head'><b>{_e(m)}</b>
                      <span class='kb-pill'>{_e(model.info.at[m, 'kategori'])}</span>
                      <span class='kb-pill'>⏱ ± {int(model.info.at[m, 'estimasi_waktu_menit'])} menit</span></div>
                      <div class='kb-tip'>👨‍🍳 {_e(model.info.at[m, 'bisikan_chef'])}</div></div>""")
                    pilih_btn.append((m, gr.Button(f"👩‍🍳 Ayo masak {m}!")))

            # ===== Buka Kulkas =====
            with gr.Column(visible=False) as scr_kulkas:
                gr.Markdown("## 🧊 Buka Kulkas\nKetik bahan yang kamu punya dengan bahasa sehari-hari.")
                with gr.Row():
                    with gr.Column(scale=3):
                        in_klik = gr.CheckboxGroup(BAHAN_KLIK, label="Klik bahan dasar yang ada di kulkasmu")
                        in_bahan = gr.Textbox(lines=2, label="Bahan lain / ceritakan dengan kalimat (ketik bebas)",
                                              placeholder="Contoh: di rumah ada telor 3, tempe sisa setengah, cabe sama kecap")
                    with gr.Column(scale=2):
                        in_busuk = gr.Textbox(lines=1, label="🕒 Bahan yang hampir busuk (opsional)",
                                              placeholder="contoh: kangkung, tahu")
                        in_waktu = gr.Radio(list(WAKTU), value="Semua", label="⏱ Waktu memasak")
                        in_dasar = gr.Checkbox(True, label="Saya punya bumbu dasar (bawang merah, bawang putih, merica)")
                b_cari_menu = gr.Button("👨‍🍳 Tanya Chef", variant="primary", size="lg")
                gr.Examples(examples=[[[], "di rumah ada telor 3, tempe sisa setengah, cabe sama kecap", ""],
                                      [["telur"], "kangkung, trasi, cabe", "kangkung"],
                                      [[], "ikan teri dll, cabe, bawang", "ikan teri"],
                                      [[], "kulkas cuma ada indomie sama sawi", ""],
                                      [["ayam", "santan"], "kemiri, sereh, daun salam", ""],
                                      [[], "chicken, garlic, ginger", ""]],
                            inputs=[in_klik, in_bahan, in_busuk])
                b_kreasi = gr.Button("🧪 Kreasi Ekstrem: ide di luar dataset", variant="secondary")
                out_kepala = gr.HTML()
                slot = []
                for k in range(3):
                    h = gr.HTML(visible=False)
                    b = gr.Button("👩‍🍳 Ayo masak!", variant="primary", visible=False)
                    slot.append((h, b))
                out_kreasi = gr.HTML()

            # ===== Cari Resep =====
            with gr.Column(visible=False) as scr_cari:
                gr.Markdown("## 📖 Cari Resep\nKetik nama masakan, AI mencari resep lengkap dengan langkahnya.")
                in_resep = gr.Textbox(lines=1, label="Nama masakan", placeholder="Contoh: rendang, gulai, orek tempe")
                b_cari = gr.Button("Cari Resep & Cara Membuat", variant="primary")
                gr.Examples(examples=[["rendang"], ["gulai"], ["Orek Tempe"], ["Aym Kcap Pdas"]], inputs=in_resep)
                out_resep = gr.HTML()

            # ===== Ayo Masak =====
            with gr.Column(visible=False) as scr_masak:
                gr.Markdown("## 👩‍🍳 Ayo Masak")
                out_masak = gr.HTML("<div class='kb-card'>Belum ada menu dipilih. Pilih menu di layar "
                                    "<b>Buka Kulkas</b> atau <b>Beranda</b>, lalu tekan <b>Ayo masak!</b>.</div>")
                b_balik = gr.Button("← Kembali ke rekomendasi")

            # ===== Laboratorium Uji =====
            with gr.Column(visible=False) as scr_uji:
                gr.Markdown("## 🧪 Laboratorium Uji\n### Fungsi utama: rekomendasi menu\n"
                            "**20 data uji** (10 normal, 10 menantang). Benar jika menu yang diharapkan muncul di Top 3.")
                t_uji = gr.Button("▶ Jalankan 20 data uji", variant="primary")
                ringkas = gr.HTML()
                tabel = gr.Dataframe(wrap=True, visible=False)

                def _uji():
                    df = jalankan_uji(model)
                    r = ringkas_uji(df)
                    tot = r.iloc[-1]
                    top1 = int((df.peringkat_harapan == 1).sum())
                    baris = "".join(f"<tr><td>{_e(x.kondisi)}</td><td>{x.jumlah}</td><td>{x.benar}</td>"
                                    f"<td>{x.salah}</td><td><b>{_e(x.akurasi)}</b></td></tr>" for x in r.itertuples())
                    h = (f"<div class='kb-card'>🧪 <b>{tot.benar} dari {tot.jumlah} benar</b> (Top-3 {tot.akurasi}) · "
                         f"Top-1 {top1}/{tot.jumlah}<table border='1' cellpadding='6' style='border-collapse:collapse;"
                         "margin-top:8px'><tr><th>Kondisi</th><th>Jumlah</th><th>Benar</th><th>Salah</th>"
                         f"<th>Akurasi</th></tr>{baris}</table></div>")
                    return h, gr.update(value=df[["no", "kondisi", "input", "menu_harapan", "prediksi_top3",
                                                  "peringkat_harapan", "hasil"]], visible=True)
                t_uji.click(_uji, None, [ringkas, tabel])

                gr.Markdown("### Validasi tambahan\nModel dilatih ulang hanya dengan data latih, lalu menebak menu "
                            "393 resep Cookpad yang disisihkan (± 30 detik).")
                t_val = gr.Button("▶ Jalankan validasi 393 resep")
                val1 = gr.Dataframe(visible=False, label="Ringkasan validasi")
                val2 = gr.Dataframe(visible=False, label="Menu yang paling sering tertukar")

                def _val():
                    a1, b1 = validasi(resep, info)
                    return gr.update(value=a1, visible=True), gr.update(value=b1, visible=True)
                t_val.click(_val, None, [val1, val2])

                gr.Markdown("### Fitur pendukung: Cari Resep\n10 kata kunci. Benar jika judul resep peringkat 1 "
                            "memuat kata kunci yang diharapkan.")
                t_uc = gr.Button("▶ Jalankan uji Cari Resep")
                tabel_c = gr.Dataframe(wrap=True, visible=False)
                t_uc.click(lambda: gr.update(value=jalankan_uji_cari(cari_resep), visible=True), None, tabel_c)

            # ===== Tentang =====
            with gr.Column(visible=False) as scr_tentang:
                gr.Markdown("## ℹ️ Tentang")
                gr.Markdown(TENTANG)

    layar = dict(beranda=scr_beranda, kulkas=scr_kulkas, cari=scr_cari, masak=scr_masak,
                 uji=scr_uji, tentang=scr_tentang)
    semua = [layar[s] for s in SCREENS] + [nav, s_nav]

    def ke(nama):
        return lambda: [gr.update(visible=(s == nama)) for s in SCREENS] + [gr.update(visible=False), False]

    demo.load(html_statistik, None, out_stat)
    b_burger.click(lambda v: [gr.update(visible=not v), not v], s_nav, [nav, s_nav])
    for k, b in nav_btn.items():
        ev = b.click(ke(k), None, semua)
        if k == "beranda":
            ev.then(html_statistik, None, out_stat)
    go_kulkas.click(ke("kulkas"), None, semua)
    go_cari.click(ke("cari"), None, semua)
    b_balik.click(ke("kulkas"), None, semua)

    # rekomendasi + tombol "Ayo masak!"
    keluaran_menu = [out_kepala] + [x for hb in slot for x in hb] + [s_menu, s_punya]
    masukan = [in_klik, in_bahan, in_busuk, in_waktu, in_dasar]
    b_cari_menu.click(proses_bahan, masukan, keluaran_menu)
    in_bahan.submit(proses_bahan, masukan, keluaran_menu)

    b_kreasi.click(proses_kreasi, [in_klik, in_bahan, in_busuk, in_dasar], out_kreasi)

    def masak_dari_hasil(k):
        def f(daftar, punya):
            if k >= len(daftar):
                return gr.update()
            catat("ayo_masak")
            return html_masak(daftar[k][0], daftar[k][1], punya)
        return f

    for k, (_, b) in enumerate(slot):
        b.click(masak_dari_hasil(k), [s_menu, s_punya], out_masak).then(ke("masak"), None, semua)

    for m, b in pilih_btn:
        b.click(lambda m=m: (catat("ayo_masak"), html_masak(m))[1], None, out_masak).then(ke("masak"), None, semua)

    b_cari.click(proses_cari, in_resep, out_resep)
    in_resep.submit(proses_cari, in_resep, out_resep)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))