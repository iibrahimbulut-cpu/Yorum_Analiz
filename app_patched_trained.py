# Patched & Trained app — KW sözlüğü güncellenmiş\n# app_patched.py — One App V2 + Keyword Builder + Trainer (auto-augment from labeled CSV)
import io, json, re, csv, base64
from pathlib import Path
from collections import Counter, defaultdict
from itertools import tee

import pandas as pd
import streamlit as st
from rapidfuzz import fuzz

PUNCT_REGEX = re.compile(r"[^\wşŞıİçÇöÖüÜğĞ\s]", flags=re.UNICODE)
DELIMS = [",", ";", "\t", "|"]

def normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = PUNCT_REGEX.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def _sanitize_text(text: str) -> str:
    text = text.replace("\ufeff", "").replace("\u00A0", " ")
    text = re.sub(r"^\s*sep\s*=\s*.*\r?\n", "", text, flags=re.IGNORECASE | re.MULTILINE)
    return text

def header_logo_center(logo_file: str, width_px: int = 260):
    logo_path = Path(__file__).parent / logo_file
    if not logo_path.exists():
        return
    b64 = base64.b64encode(logo_path.read_bytes()).decode()
    st.markdown(
        f"""
        <div style="width:100%; display:flex; justify-content:center; align-items:center; margin: 12px 0 12px 0;">
            <img src="data:image/png;base64,{b64}" style="width:{width_px}px; height:auto;" />
        </div>
        """,
        unsafe_allow_html=True,
    )

def read_csv_smart(uploaded_file) -> pd.DataFrame:
    raw = uploaded_file.read()
    uploaded_file.seek(0)
    encs = ["utf-8", "utf-8-sig", "cp1254", "iso-8859-9", "latin1"]
    for enc in encs:
        try:
            txt = raw.decode(enc, "strict")
            txt = _sanitize_text(txt)
            sample = txt[:4096]
            try:
                sniffed = csv.Sniffer().sniff(sample, delimiters=","+";|\t")
                df = pd.read_csv(io.StringIO(txt), dialect=sniffed)
                if df.shape[1] > 1:
                    return df
            except Exception:
                pass
            try:
                df = pd.read_csv(io.StringIO(txt), sep=None, engine="python")
                if df.shape[1] > 1:
                    return df
            except Exception:
                pass
            for sep in DELIMS:
                try:
                    df = pd.read_csv(io.StringIO(txt), sep=sep)
                    if df.shape[1] > 1:
                        return df
                except Exception:
                    continue
        except Exception:
            continue
    txt = raw.decode("latin1", "replace")
    txt = _sanitize_text(txt)
    for sep in DELIMS:
        try:
            df = pd.read_csv(io.StringIO(txt), sep=sep)
            if df.shape[1] > 1:
                return df
        except Exception:
            continue
    return pd.read_csv(io.StringIO(txt), header=None)

def split_id_comment_if_single_col(df: pd.DataFrame) -> pd.DataFrame:
    if df.shape[1] > 1:
        return df
    s = df.iloc[:, 0].astype(str).str.strip()
    sample = s.head(50)
    counts = {d: sample.str.contains(re.escape(d)).sum() for d in DELIMS}
    delim = max(counts, key=counts.get) if max(counts.values()) > 0 else None
    if delim:
        parts = s.str.split(delim, n=1, regex=False)
        left = parts.str.get(0).fillna("").str.strip()
        right = parts.str.get(1).fillna("").str.strip()
        id_series = left.str.extract(r"(\d+)", expand=False)
        comment_series = right.str.replace(r'^\s*["“”\']', "", regex=True)\
                              .str.replace(r'["“”\']\s*$', "", regex=True)
        out = pd.DataFrame({"id": id_series, "comment": comment_series})
        needs_regex = out["id"].isna()
        if needs_regex.any():
            fb = s[needs_regex].str.extract(r'^\s*(\d+)\s*[,;|\t]\s*(.*)$', expand=True)
            out.loc[needs_regex, "id"] = fb[0]
            out.loc[needs_regex, "comment"] = fb[1]
        return out
    m = s.str.extract(r'^\s*(\d+)\s*[,;|\t]\s*(.*)$', expand=True)
    if m.notna().any().any():
        return pd.DataFrame({"id": m[0], "comment": m[1]})
    return df

def to_lower_stripped(cols):
    return [str(c).strip().lower() for c in cols]

COMMENTS_MAP = {
    "id": ["id","özel sıralama","ozel siralama","sıra","sira","index","idx","no"],
    "comment": ["comment","yorum","yorum metni","yorumlar","text","review","mesaj"],
}
PRODUCTS_MAP = {
    "product_name": ["product_name","ürün","urun","ürün adı","urun adi","name","product","productname"],
    "keywords": ["keywords","anahtar","anahtar kelimeler","etiketler","tags","keyword"],
}
CATEGORIES_MAP = {
    "category_name": ["category_name","kategori","kategori adı","kategori adi","name","category"],
    "keywords": ["keywords","anahtar","anahtar kelimeler","etiketler","tags","keyword"],
}

def try_map_columns(df: pd.DataFrame, mapping: dict):
    df = df.copy()
    df.columns = to_lower_stripped(df.columns)
    rename = {}
    for target, alts in mapping.items():
        for c in df.columns:
            if c in [a.lower() for a in alts]:
                rename[c] = target; break
    return df.rename(columns=rename)

def manual_map_ui(df: pd.DataFrame, required: list, label: str):
    st.markdown(f"**{label} — Sütun Eşleme (manuel)**")
    options = ["--seç--"] + list(df.columns)
    selection, cols = {}, st.columns(len(required))
    for i, need in enumerate(required):
        with cols[i]:
            selection[need] = st.selectbox(f"{need}", options, key=f"{label}_{need}")
    if all(selection[k] != "--seç--" for k in required):
        mapped = pd.DataFrame()
        for k in required: mapped[k] = df[selection[k]]
        st.success(f"{label}: manuel eşleme uygulandı.")
        return mapped
    else:
        st.warning(f"{label}: lütfen tüm alanları seçin.")
        return None

def norm_ok(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def match_any(text, patterns):
    return any(re.search(p, text) for p in patterns)

KW = {'(İlişkisiz/Şaka)': [],
 'Eksik Ürün': [],
 'Fiyat-Performans Sorunu': [],
 'Fiş Sorunu': [],
 'Gecikme': [],
 'Genel Memnuniyetsizlik': [],
 'Hatalı Ürün': [],
 'Hijyen & Güven': [],
 'Hizmet': [],
 'Hizmet ': [],
 'Kalite': [],
 'Lezzet': [],
 'Nötr': [],
 'Paketleme ': [],
 'Porsiyon': [],
 'Servis Seti': [],
 'Takdir/Teşekkür': [],
 'Teslimat': [],
 'Uygulama Problemleri': [],
 'eksik_dogrudan': ['\\bballı\\ hardal\\b',
                    '\\bdomates\\ salatalık\\b',
                    '\\bekmek\\ gelmedi\\b',
                    '\\bekmek\\ yok\\b',
                    '\\bekmek\\b',
                    '\\beksik(ti|)\\b',
                    '\\beksik\\ geldi\\b',
                    '\\beksik\\ ürün\\b',
                    '\\beksik\\b',
                    '\\bekstra\\ sos\\b',
                    '\\bekstra\\b',
                    '\\bgeldi\\b',
                    '\\bgelmedi\\b',
                    '\\bgönderilmemiş\\b',
                    '\\bhardal\\ sos\\b',
                    '\\bher\\ şey\\b',
                    '\\bhiçbir\\ şey\\b',
                    '\\bkonmam(ış|ı)\\b',
                    '\\bpatates\\ kızartması\\b',
                    '\\bpatates\\b',
                    '\\bsadece\\b',
                    '\\bsipariş\\ verdim\\b',
                    '\\bsipariş\\b',
                    '\\bsiparişim\\ eksik\\b',
                    '\\bsiparişim\\b',
                    '\\bsos\\ yok\\b',
                    '\\bsos\\ yoktu\\b',
                    '\\bsos\\b',
                    '\\btavuk\\b',
                    '\\bteslim edilmedi\\b',
                    '\\bunutulmuş\\b',
                    '\\byok\\b',
                    '\\byoktu\\b',
                    '\\bürün\\b',
                    '\\bşey\\b'],
 'eksik_yanurun': ['\\bayran\\b',
                   '\\bekmek\\b',
                   '\\bikram\\b',
                   '\\bkola\\b',
                   '\\blimonata\\b',
                   '\\bpeçete\\b',
                   '\\bsos\\b',
                   '\\btatlı\\b',
                   '\\bçatal\\b'],
 'eski_deneyim': ['\\bbu sefer\\b',
                  '\\bdaha önce\\b',
                  '\\beskiden\\b',
                  '\\bgünden güne\\b',
                  '\\bher zaman\\b',
                  '\\bönceden\\b',
                  '\\bönceki sipariş(ler|)e\\b'],
 'fiyat_porsiyon': ['\\bbu fiyata\\b', '\\bfiyat( performans|)\\b', '\\bparasına\\b'],
 'genel': ['\\b300\\ lira\\b',
           '\\b500\\ lira\\b',
           '\\bacı\\ sos\\b',
           '\\balerjim\\ var\\b',
           '\\balerjim\\b',
           '\\baltı\\ yanmıştı\\b',
           '\\baltı\\b',
           '\\basla\\b',
           '\\bavokadoyu\\ ezme\\b',
           '\\bavokadoyu\\b',
           '\\bayran\\ aşı\\b',
           '\\bazdı\\ ilk\\b',
           '\\baçıklamaları\\ okuyun\\b',
           '\\baçıklamaları\\b',
           '\\bbahsis\\ vermeme\\b',
           '\\bbahsis\\b',
           '\\bbakkal\\ ekmeği\\b',
           '\\bbakkal\\b',
           '\\bbelirtmek\\ zorunda\\b',
           '\\bbelirtmek\\b',
           '\\bbelirtmiştim\\b',
           '\\bbelki\\ pul\\b',
           '\\bbelki\\b',
           '\\bbeğenmedim\\b',
           '\\bbiberli\\ acı\\b',
           '\\bbiberli\\b',
           '\\bbile\\ değil\\b',
           '\\bbile\\b',
           '\\bbilgi\\ fişi\\b',
           '\\bbilgi\\b',
           '\\bbiraz\\ ince\\b',
           '\\bbiraz\\b',
           '\\bbirbirine\\ girmiş\\b',
           '\\bbirbirine\\b',
           '\\bbowl\\ kaç\\b',
           '\\bbowl\\b',
           '\\bbuna\\ 300\\b',
           '\\bbunu\\b',
           '\\bbuz\\ gibi\\b',
           '\\bbuz\\ gibiydi\\b',
           '\\bbuz\\b',
           '\\bböyle\\ değildi\\b',
           '\\bcacık\\ dökülmüş\\b',
           '\\bchicken\\ katsu\\b',
           '\\bdahi\\b',
           '\\bdakika\\ sonra\\b',
           '\\bdakika\\b',
           '\\bdedim\\ yine\\b',
           '\\bdedim\\b',
           '\\bdememe\\ rağmen\\b',
           '\\bdereotu\\ olmasın\\b',
           '\\bdeğil\\ bakkal\\b',
           '\\bdeğil\\ normal\\b',
           '\\bdeğil\\b',
           '\\bdeğildi\\ sebzeler\\b',
           '\\bdeğildi\\b',
           '\\bdeğmez\\b',
           '\\bdikkat\\b',
           '\\bdikkate\\ alınmamış\\b',
           '\\bdikkate\\b',
           '\\bdilimi\\ inceliğindeki\\b',
           '\\bdolayisi\\ tatmadan\\b',
           '\\bdolayisi\\b',
           '\\bdomates\\ salatalık\\b',
           '\\bdomates\\ çorbası\\b',
           '\\bdoyurucu\\ lezzetliydi\\b',
           '\\bdoğranabilir\\b',
           '\\bdökülmüş\\ geldi\\b',
           '\\bdökülmüş\\b',
           '\\bekleme\\ çıkarma\\b',
           '\\bekleme\\b',
           '\\beklerseniz\\ lezzetli\\b',
           '\\beklerseniz\\b',
           '\\bekmek\\ uygun\\b',
           '\\bekmek\\b',
           '\\bekmeği\\ gönderin\\b',
           '\\bekmeği\\b',
           '\\beksik\\ geliyor\\b',
           '\\beksik\\b',
           '\\belinize\\ sağlık\\b',
           '\\bellerinize\\ sağlık\\b',
           '\\betmez\\b',
           '\\betmiyorum\\ 500\\b',
           '\\bezme\\ şeklinde\\b',
           '\\bezme\\b',
           '\\bfalafele\\ soğan\\b',
           '\\bfalafele\\b',
           '\\bfaturaya\\ ihtiyacım\\b',
           '\\bfaturaya\\b',
           '\\bfena\\ değil\\b',
           '\\bfena\\ değildi\\b',
           '\\bfena\\b',
           '\\bfiyat\\b',
           '\\bfiyatına\\ göre\\b',
           '\\bfiyatına\\b',
           '\\bfiş\\ gönderilmiyor\\b',
           '\\bfiş\\b',
           '\\bfişi\\ göndermişsiniz\\b',
           '\\bfişi\\ isterim\\b',
           '\\bfişi\\ çıktı\\b',
           '\\bfişi\\b',
           '\\bformda\\ gönderin\\b',
           '\\bformda\\b',
           '\\bgayet\\ güzeldi\\b',
           '\\bgeldi\\ ekmek\\b',
           '\\bgeldi\\ kaplar\\b',
           '\\bgeldi\\ soğuktu\\b',
           '\\bgeldi\\ ürünler\\b',
           '\\bgeldi\\b',
           '\\bgelip\\ geç\\b',
           '\\bgelip\\b',
           '\\bgeliyor\\ saatten\\b',
           '\\bgeliyor\\b',
           '\\bgelmedi\\ notta\\b',
           '\\bgelmedi\\b',
           '\\bgelmeli\\b',
           '\\bgelmesi\\ okey\\b',
           '\\bgelmesi\\b',
           '\\bgelmiş\\b',
           '\\bgenel\\ olarak\\b',
           '\\bgeç\\ geldi\\b',
           '\\bgeç\\ gelmesi\\b',
           '\\bgeç\\b',
           '\\bgibi\\ değil\\b',
           '\\bgibi\\b',
           '\\bgibiydi\\ malzemeler\\b',
           '\\bgibiydi\\b',
           '\\bgirmiş\\b',
           '\\bgönderilmedi\\b',
           '\\bgönderilmiyor\\b',
           '\\bgönderin\\ notlarda\\b',
           '\\bgönderin\\b',
           '\\bgöndermemişsiniz\\ zorlandım\\b',
           '\\bgöndermemişsiniz\\b',
           '\\bgöndermişsiniz\\ normalde\\b',
           '\\bgöndermişsiniz\\ yazarkasa\\b',
           '\\bgöndermişsiniz\\b',
           '\\bgöre\\b',
           '\\bgözlerimin\\ altı\\b',
           '\\bgözlerimin\\b',
           '\\bgüzel\\b',
           '\\bgüzeldi\\b',
           '\\bhardallı\\ sosum\\b',
           '\\bhardallı\\b',
           '\\bhavuç\\ olmaması\\b',
           '\\bhavuç\\ olmasın\\b',
           '\\bhavuç\\b',
           '\\bher\\ seferinde\\b',
           '\\bher\\ zaman\\b',
           '\\bher\\ zamanki\\b',
           '\\bher\\ şey\\b',
           '\\bher\\b',
           '\\bhiç\\ tavsiye\\b',
           '\\bhızlı\\ geldi\\b',
           '\\bhızlı\\b',
           '\\bihtiyacım\\ var\\b',
           '\\bihtiyacım\\b',
           '\\bikram\\ teşekkürler\\b',
           '\\bikram\\b',
           '\\bikramı\\ teşekkürler\\b',
           '\\bilk\\ defa\\b',
           '\\bilk\\ siparişimde\\b',
           '\\binanılır\\ gibi\\b',
           '\\bince\\ doğranabilir\\b',
           '\\bince\\b',
           '\\binceliğindeki\\ köftelerini\\b',
           '\\bistedim\\b',
           '\\bistemedim\\ yoğun\\b',
           '\\bistemedim\\b',
           '\\bistememe\\ rağmen\\b',
           '\\bistemiyorum\\ dedim\\b',
           '\\bistemiyorum\\ yazmamıza\\b',
           '\\biyi\\b',
           '\\biyiydi\\ soğuk\\b',
           '\\biyiydi\\b',
           '\\bizin\\ vermiyor\\b',
           '\\bizin\\b',
           '\\biçindeki\\ yeşillik\\b',
           '\\biçine\\b',
           '\\bkadar\\ yüksek\\b',
           '\\bkadar\\b',
           '\\bkaldırıldı\\b',
           '\\bkalmadım\\b',
           '\\bkaloridir\\b',
           '\\bkapta\\ göndermişsiniz\\b',
           '\\bkapta\\b',
           '\\bkart\\ gelmeli\\b',
           '\\bkart\\b',
           '\\bkartondu\\ tavuk\\b',
           '\\bkaç\\ kaloridir\\b',
           '\\bkaç\\b',
           '\\bkaşık\\ göndermemişsiniz\\b',
           '\\bkaşık\\b',
           '\\bkokusu\\b',
           '\\bkonmuş\\b',
           '\\bkotu\\b',
           '\\bkoymuşsunuz\\b',
           '\\bkram\\ teşekkürler\\b',
           '\\bkuru\\ fasulye\\b',
           '\\bkuru\\b',
           '\\bkurye\\ iyiydi\\b',
           '\\bkurye\\b',
           '\\bkötü\\b',
           '\\bküçük\\ lezzet\\b',
           '\\bkısa\\ sürede\\b',
           '\\blahana\\ domates\\b',
           '\\blahana\\ turşusu\\b',
           '\\bleyla\\ anne\\b',
           '\\blezzet\\ güzel\\b',
           '\\blezzetli\\ olur\\b',
           '\\blezzetli\\ sıcak\\b',
           '\\blezzetli\\b',
           '\\blezzetliydi\\b',
           '\\blira\\ verdim\\b',
           '\\blira\\ çöp\\b',
           '\\blira\\b',
           '\\blütfen\\b',
           '\\bmakarnanın\\b',
           '\\bmalzemeler\\ sürekli\\b',
           '\\bmalzemeler\\b',
           '\\bmaydonoz\\ eklerseniz\\b',
           '\\bmaydonoz\\b',
           '\\bmemnun\\ kalmadım\\b',
           '\\bmemnun\\b',
           '\\bmenemen\\ yanında\\b',
           '\\bmenemen\\b',
           '\\bmetropol\\ kart\\b',
           '\\bmetropol\\b',
           '\\bmigros\\ fişi\\b',
           '\\bmigros\\b',
           '\\bmor\\ lahana\\b',
           '\\bmor\\b',
           '\\bmultinet\\ kaldırıldı\\b',
           '\\bmultinet\\b',
           '\\bnasıl\\ kadar\\b',
           '\\bnormal\\ formda\\b',
           '\\bnormal\\b',
           '\\bnormalde\\ kartondu\\b',
           '\\bnot\\ dikkate\\b',
           '\\bnot\\b',
           '\\bnota\\b',
           '\\bnotlar\\b',
           '\\bnotlara\\ dikkat\\b',
           '\\bnotlara\\b',
           '\\bnotlarda\\ belirtmek\\b',
           '\\bnotlarda\\b',
           '\\bnotta\\ belirtmiştim\\b',
           '\\bnotta\\b',
           '\\bnotum\\ dikkate\\b',
           '\\bnotuna\\ rağmen\\b',
           '\\bokey\\ değildi\\b',
           '\\bokey\\b',
           '\\bokunmamış\\b',
           '\\bokuyun\\ lütfen\\b',
           '\\bokuyun\\b',
           '\\bolmaması\\ yazmıştım\\b',
           '\\bolmaması\\b',
           '\\bolmasın\\ alerjim\\b',
           '\\bolmasın\\ dedim\\b',
           '\\bolmasın\\ demiştim\\b',
           '\\bolmasın\\b',
           '\\bolur\\b',
           '\\bonun\\ dışında\\b',
           '\\bopsiyonları\\ yok\\b',
           '\\bopsiyonları\\b',
           '\\bpahalı\\b',
           '\\bpaketleme\\ özenliydi\\b',
           '\\bpaketleme\\b',
           '\\bpaketten\\ migros\\b',
           '\\bpaketten\\b',
           '\\bparaya\\ değmez\\b',
           '\\bparaya\\b',
           '\\bpatates\\b',
           '\\bpilav\\b',
           '\\bplastik\\ kapta\\b',
           '\\bplastik\\b',
           '\\bporsiyonlar\\ küçük\\b',
           '\\bpuan\\ vermeden\\b',
           '\\bpuan\\b',
           '\\bpuanı\\ nasıl\\b',
           '\\bpul\\ biberli\\b',
           '\\bpul\\b',
           '\\brağmen\\ konmuş\\b',
           '\\brağmen\\b',
           '\\bresmen\\b',
           '\\brestauranta\\ ulaşamıyorum\\b',
           '\\brestauranta\\b',
           '\\brestorana\\ ulaşılamıyor\\b',
           '\\brestorana\\b',
           '\\bsaatten\\ kısa\\b',
           '\\bsaatten\\b',
           '\\bsalatalık\\ dilimi\\b',
           '\\bsalatalık\\ istemiyorum\\b',
           '\\bsalatalık\\b',
           '\\bsarimsak\\ sosu\\b',
           '\\bsarimsak\\b',
           '\\bsağlık\\b',
           '\\bsebzeler\\ biraz\\b',
           '\\bsebzeler\\b',
           '\\bsepette\\ ekleme\\b',
           '\\bsepette\\b',
           '\\bsipariş\\ ettim\\b',
           '\\bsipariş\\ notlarını\\b',
           '\\bsipariş\\ verdim\\b',
           '\\bsipariş\\ veriyordum\\b',
           '\\bsipariş\\b',
           '\\bsiparişimde\\ böyle\\b',
           '\\bsize\\ puan\\b',
           '\\bsize\\b',
           '\\bsizin\\b',
           '\\bsondu\\ leyla\\b',
           '\\bsonra\\ geldi\\b',
           '\\bsonra\\b',
           '\\bsos\\ gönderilebilir\\b',
           '\\bsosu\\ gelmedi\\b',
           '\\bsosu\\b',
           '\\bsosum\\ gönderilmedi\\b',
           '\\bsosum\\b',
           '\\bsoğan\\ istemedim\\b',
           '\\bsoğan\\ kokusu\\b',
           '\\bsoğan\\ maydonoz\\b',
           '\\bsoğan\\b',
           '\\bsoğuk\\ gelip\\b',
           '\\bsoğuk\\b',
           '\\bsoğuktu\\ beğenmedim\\b',
           '\\bsoğuktu\\b',
           '\\bsürekli\\ eksik\\b',
           '\\bsürekli\\b',
           '\\bsıcacık\\ geldi\\b',
           '\\bsıcacık\\b',
           '\\bsıcak\\ geldi\\b',
           '\\bsıcak\\ hızlı\\b',
           '\\bsıcak\\ lezzetli\\b',
           '\\bsıcak\\b',
           '\\bsıcaktı\\b',
           '\\btam\\b',
           '\\btatmadan\\ veriyorum\\b',
           '\\btatmadan\\b',
           '\\btavsiye\\ etmiyorum\\b',
           '\\btavuk\\ azdı\\b',
           '\\btavuk\\ pilav\\b',
           '\\btavuk\\b',
           '\\bteşekkür\\ ederim\\b',
           '\\bteşekkür\\b',
           '\\bteşekkürler\\b',
           '\\bturşusu\\ olmasın\\b',
           '\\bulaşamıyorum\\b',
           '\\bulaşılamıyor\\b',
           '\\buygulama\\ size\\b',
           '\\buygulama\\b',
           '\\buygun\\ değil\\b',
           '\\buygun\\b',
           '\\bvar\\ restauranta\\b',
           '\\bvar\\b',
           '\\bverdim\\ cidden\\b',
           '\\bverdim\\b',
           '\\bvermeden\\ bahsis\\b',
           '\\bvermeden\\b',
           '\\bvermeme\\ izin\\b',
           '\\bvermeme\\b',
           '\\bvermiyor\\ dolayisi\\b',
           '\\bvermiyor\\b',
           '\\bwrap\\b',
           '\\byanlış\\ geldi\\b',
           '\\byanlış\\ sipariş\\b',
           '\\byanlış\\ ürün\\b',
           '\\byanlış\\b',
           '\\byanmıştı\\b',
           '\\byanında\\ ekmek\\b',
           '\\byanında\\b',
           '\\byazarkasa\\ fişi\\b',
           '\\byazmamıza\\ rağmen\\b',
           '\\byazmıştım\\ yine\\b',
           '\\byazmıştım\\b',
           '\\byemek\\b',
           '\\byemekler\\ sıcak\\b',
           '\\byemekler\\b',
           '\\byerine\\b',
           '\\byine\\ koymuşsunuz\\b',
           '\\byine\\b',
           '\\byok\\b',
           '\\byoğun\\ soğan\\b',
           '\\byoğun\\b',
           '\\byüksek\\ inanılır\\b',
           '\\bzam\\b',
           '\\bzamanki\\ gibi\\b',
           '\\bzorlandım\\b',
           '\\bzorunda\\ kalıyoruz\\b',
           '\\bzorunda\\b',
           '\\bçatal\\ kaşık\\b',
           '\\bçatal\\b',
           '\\bçorba\\ cacık\\b',
           '\\bçorba\\b',
           '\\bçorbası\\ yerine\\b',
           '\\bçorbası\\b',
           '\\bçöpe\\ attım\\b',
           '\\bçıkarma\\ opsiyonları\\b',
           '\\bçıkarma\\b',
           '\\bçıktı\\ memnun\\b',
           '\\bçıktı\\b',
           '\\bözellikle\\b',
           '\\bözenliydi\\ yemekler\\b',
           '\\bözenliydi\\b',
           '\\bözensiz\\b',
           '\\bürün\\ geldi\\b',
           '\\bürün\\ gönderildi\\b',
           '\\bürün\\b',
           '\\bürünler\\ sıcaktı\\b',
           '\\bürünler\\b',
           '\\büzerine\\b',
           '\\bızgara\\ tavuk\\b',
           '\\bızgara\\b',
           '\\bşeklinde\\ değil\\b',
           '\\bşeklinde\\b',
           '\\bşinitzel\\b'],
 'hijyen_bozuk': ['\\balerji\\ notuna\\b',
                  '\\balerji\\b',
                  '\\bavokado\\b',
                  '\\bbayat\\ gibiydi\\b',
                  '\\bbayat\\ tavuk\\b',
                  '\\bbayat\\b',
                  '\\bbozuk\\ gibiydi\\b',
                  '\\bbozuk\\b',
                  '\\bbuz\\ gibi\\b',
                  '\\bdikkat\\ edilmedi\\b',
                  '\\bdikkat\\b',
                  '\\bdünden\\ kalma\\b',
                  '\\bedilmedi\\b',
                  '\\bekmek\\ bayat\\b',
                  '\\bekmek\\b',
                  '\\bekşi(miş|)\\b',
                  '\\bgeldi\\b',
                  '\\bgeç\\ geldi\\b',
                  '\\bgibi\\b',
                  '\\bgibiydi\\b',
                  '\\bhastane(ye|ye gittim|lik)\\b',
                  '\\bher\\ şey\\b',
                  '\\bkok(u|uyordu|uyor)\\b',
                  '\\bkötü\\b',
                  '\\bküflü\\b',
                  '\\bkıl\\ çıktı\\b',
                  '\\bmide (bulant|bozul)\\w*',
                  '\\bnotuna\\ dikkat\\b',
                  '\\bnotuna\\b',
                  '\\bpilav\\ bayat\\b',
                  '\\bpilav\\b',
                  '\\bpirinç\\ bayat\\b',
                  '\\bpis\\b',
                  '\\bsağlık riski\\b',
                  '\\bsoğuk\\b',
                  '\\bsıcak\\ geldi\\b',
                  '\\btadı\\ kötü\\b',
                  '\\btarihi? geçmiş\\b',
                  '\\btavuk\\ kokuyordu\\b',
                  '\\btavuk\\b',
                  '\\byeşillikler\\ çürük\\b',
                  '\\byeşillikler\\b',
                  '\\bzehirlend(im|ik)\\b',
                  '\\bçiğ\\b',
                  '\\bçür(ük|ümüş)\\b',
                  '\\bçürük\\b',
                  '\\bçıktı\\b'],
 'hijyen_paket': ['\\bak(m|)ış\\b',
                  '\\bdök(ül|ülm)üş\\b',
                  '\\bmühür\\b',
                  '\\byağ içinde\\b',
                  '\\bıslak ambalaj\\b'],
 'hijyen_pisirilmemis': ['\\biy(i|) pişmemi?ş\\b',
                         '\\biçi (pespembe|pempe)\\b',
                         '\\bkanlı tavuk\\b',
                         '\\bçiğ\\b'],
 'hijyen_saklama_isitma': ['\\bbekle(mi)?ş\\b',
                           '\\bdefalarca ısıtılm(ış|a)\\b',
                           '\\bdolapt(an|an çıkarmışlar)\\b',
                           '\\bdünden kalm(ış|a)\\b',
                           '\\bendüstriyel\\b',
                           '\\bfabrikasyon\\b',
                           '\\bmikro ?dalga\\b'],
 'hijyen_yabanci': ['\\bböcek\\b',
                    '\\bkıl\\b',
                    '\\bplastik\\b',
                    '\\bsaç\\b',
                    '\\btaş\\b',
                    '\\btoprak\\b',
                    '\\btüy\\b',
                    '\\bçamur\\b'],
 'kalite': ['\\b(fabrikasyon|endüstriyel)\\b',
            '\\balakasi\\ yok\\b',
            '\\balakası\\ yok\\b',
            '\\balakası\\b',
            '\\bbowl\\b',
            '\\bbuz\\ gibi\\b',
            '\\bcogu\\ urun\\b',
            '\\bdeğil\\b',
            '\\bdeğildi\\b',
            '\\bdiğerleri\\ güzeldi\\b',
            '\\beklenmemis\\ sadece\\b',
            '\\beski(t|)den (iyiydi|böyle değildi|bozmuşsunuz)\\b',
            '\\bgeldi\\b',
            '\\bgenel\\ olarak\\b',
            '\\bgibi\\ değil\\b',
            '\\bgibi\\b',
            '\\bgibiydi\\b',
            '\\bgorseli\\ alakasi\\b',
            '\\bgörsel(le)? alakası yok\\b',
            '\\bgörseldeki\\ gibi\\b',
            '\\bgörseldeki\\b',
            '\\bgörselden\\ farklı\\b',
            '\\bgörselden\\b',
            '\\bgörselle\\ alakası\\b',
            '\\bgörselle\\b',
            '\\bgörseller(i|) değiştirin\\b',
            '\\bgüzel\\b',
            '\\bgüzeldi\\b',
            '\\bhayal\\ kırıklığı\\b',
            '\\bhazır\\ market\\b',
            '\\bhazır\\b',
            '\\bher zamanki gibi değildi\\b',
            '\\biyi\\b',
            '\\bkadar\\b',
            '\\bkalite(si)? (düşmüş|bozulmuş)\\b',
            '\\bköfte\\b',
            '\\bkötü\\b',
            '\\bkötüydü\\b',
            '\\bkıtır\\ kıtır\\b',
            '\\bmalzemeler özensiz\\b',
            '\\bmarket ürünü\\b',
            '\\bmarket\\ ürünü\\b',
            '\\bmarket\\b',
            '\\bmarul\\ misir\\b',
            '\\bmarul\\b',
            '\\bpilav\\ kötü\\b',
            '\\bpilav\\ kötüydü\\b',
            '\\bpilav\\ tavuk\\b',
            '\\bpilav\\b',
            '\\bresim(le)? (alakası|fark)\\b',
            '\\bresim\\ gorseli\\b',
            '\\bresimle\\b',
            '\\bsadece\\ marul\\b',
            '\\bsadece\\b',
            '\\bschnitzel\\ hazır\\b',
            '\\bschnitzel\\b',
            '\\bsunum\\b',
            '\\btadı\\b',
            '\\btavsiye\\ etmiyorum\\b',
            '\\btavuk\\ kuruydu\\b',
            '\\btavuk\\ var\\b',
            '\\btavuk\\b',
            '\\btaze\\ değil\\b',
            '\\btaş\\ gibi\\b',
            '\\btaş\\ gibiydi\\b',
            '\\burun\\ eklenmemis\\b',
            '\\bvar\\b',
            '\\byediğim\\ kötü\\b',
            '\\byok\\ cogu\\b',
            '\\byok\\b',
            '\\bözensiz\\b',
            '\\bürünü\\b'],
 'lezzet_olumlu': ['\\b10/10\\b',
                   '\\bbayıld(ım|ık)\\b',
                   '\\bgayet güzel\\b',
                   '\\blezzet(li| harika| efsane)\\b',
                   '\\bmükemmel\\b',
                   '\\bolay(y|)\\b',
                   '\\bçok güzel\\b',
                   '\\bşahane\\b'],
 'lezzet_olumsuz': ['\\başırı (tuzlu|yağlı|acı)\\b',
                    '\\bbaharat(ı)? (yok|fazla)\\b',
                    '\\bbeğenmedim\\b',
                    '\\bhamur(gibi)?\\b',
                    '\\bhiç tad(ı|) (yok|yoktu)\\b',
                    '\\bkuru(ydu|)\\b',
                    '\\blastik gibi\\b',
                    '\\blezzetsiz\\b',
                    '\\bsevmedim\\b',
                    '\\btatsız\\b',
                    '\\btaş gibi\\b',
                    '\\byanık\\b',
                    '\\bçok (tuzlu|yağlı|acı)\\b'],
 'porsiyon': ['\\baz(dı|)\\b',
              '\\bazdı\\b',
              '\\başırı\\ küçük\\b',
              '\\bbowl\\b',
              '\\bbu fiyata (göre|)\\b',
              '\\bdeğil\\b',
              '\\bdoyurmadı\\b',
              '\\bdoyurucu\\ değil\\b',
              '\\bdoyurucu\\b',
              '\\bfiyata\\ göre\\b',
              '\\bgeldi\\b',
              '\\bgörseldeki kadar dolu değildi\\b',
              '\\bher\\ şey\\b',
              '\\biyi\\b',
              '\\bkabın yarısı\\b',
              '\\bküçük\\b',
              '\\bküçüktü\\b',
              '\\blezzetli\\ porsiyon\\b',
              '\\bmiktarı\\ azdı\\b',
              '\\bparça\\ tavuk\\b',
              '\\bparça\\b',
              '\\bpilav\\b',
              '\\bporsiyon( (çok )?küçük| az)\\b',
              '\\bporsiyon\\ azalmış\\b',
              '\\bporsiyon\\ aşırı\\b',
              '\\bporsiyon\\ inanılmaz\\b',
              '\\bporsiyon\\ küçük\\b',
              '\\bporsiyon\\ küçüktü\\b',
              '\\bporsiyon\\b',
              '\\bporsiyonu\\ azdı\\b',
              '\\bporsiyonu\\b',
              '\\bsipariş\\b',
              '\\btavuk\\ miktarı\\b',
              '\\btavuk\\ pilav\\b',
              '\\btavuk\\b',
              '\\byok\\b'],
 'servis_seti': ['\\badres\\ bulma\\b',
                 '\\badres\\b',
                 '\\bbaharat\\ seti\\b',
                 '\\bbaharat\\b',
                 '\\bbelki\\ smash\\b',
                 '\\bbulma\\ kötü\\b',
                 '\\bbulma\\b',
                 '\\bburgerin\\ sarildigi\\b',
                 '\\bburgerin\\b',
                 '\\bbıçak\\b',
                 '\\bcekmisti\\ belki\\b',
                 '\\bcekmisti\\b',
                 '\\bcok\\ cekmisti\\b',
                 '\\bcok\\b',
                 '\\beklenmiş\\ baharat\\b',
                 '\\beklenmiş\\b',
                 '\\bekmek\\ konusu\\b',
                 '\\bekmek\\b',
                 '\\bgeldi\\ sos\\b',
                 '\\bgeldi\\b',
                 '\\bistemedim\\ eklenmiş\\b',
                 '\\bistemedim\\b',
                 '\\bkagit\\ cok\\b',
                 '\\bkagit\\b',
                 '\\bkaşık\\ istemedim\\b',
                 '\\bkaşık\\b',
                 '\\bkonusu\\b',
                 '\\bkurye\\ adres\\b',
                 '\\bkurye\\b',
                 '\\bkötü\\ çorba\\b',
                 '\\bkötü\\b',
                 '\\bkürdan\\b',
                 '\\bpeçete\\b',
                 '\\bplastik\\ çatal\\b',
                 '\\bplastik\\b',
                 '\\brezil\\b',
                 '\\bsaat\\ sonra\\b',
                 '\\bsaat\\b',
                 '\\bsarildigi\\ yagli\\b',
                 '\\bsarildigi\\b',
                 '\\bservis\\b',
                 '\\bseti\\ yok\\b',
                 '\\bseti\\b',
                 '\\bsmash\\ hamburgeri\\b',
                 '\\bsonra\\ geldi\\b',
                 '\\bsonra\\b',
                 '\\bsos\\ yoktu\\b',
                 '\\bsos\\b',
                 '\\btuz\\b',
                 '\\byagli\\ kagit\\b',
                 '\\byagli\\b',
                 '\\byanlış\\ ürün\\b',
                 '\\byanlış\\b',
                 '\\byok\\b',
                 '\\byoktu\\ rezil\\b',
                 '\\byoktu\\b',
                 '\\bçatal\\ kaşık\\b',
                 '\\bçatal\\b',
                 '\\bçorba\\ yanlış\\b',
                 '\\bçorba\\b',
                 '\\bçubukla\\b',
                 '\\bürün\\ ekmek\\b',
                 '\\bürün\\b'],
 'teslimat_gelmedi': ['\\bg(ə|e)lmedi\\b',
                      '\\bgüvenliğe\\b',
                      '\\biptal\\b',
                      '\\bkurye aramadı\\b',
                      '\\bteslim (edildi gözüküyor|edildi yazıyor)\\b',
                      '\\byanlış adrese\\b'],
 'teslimat_kurye': ['\\baramad(ı|ı)\\b',
                    '\\bbuz\\ gibi\\b',
                    '\\bbuz\\ gibiydi\\b',
                    '\\bbuz\\b',
                    '\\bdogrusu\\ tedlim\\b',
                    '\\bdogrusu\\b',
                    '\\bedildi\\ görünüyor\\b',
                    '\\bedildi\\b',
                    '\\bedilmedi\\b',
                    '\\bfalafel\\ geldi\\b',
                    '\\bfalafel\\b',
                    '\\bgeldi\\ dogrusu\\b',
                    '\\bgeldi\\b',
                    '\\bgelmedi\\b',
                    '\\bgeç\\ geldi\\b',
                    '\\bgeç\\b',
                    '\\bgibi\\ geldi\\b',
                    '\\bgibi\\b',
                    '\\bhızlı\\ geldi\\b',
                    '\\biletişim\\b',
                    '\\bistedim\\ falafel\\b',
                    '\\bistedim\\ orman\\b',
                    '\\bistedim\\b',
                    '\\bkaba\\b',
                    '\\bkurye\\b',
                    '\\bmagnplya\\ istedim\\b',
                    '\\bmagnplya\\b',
                    '\\boreolu\\ magnplya\\b',
                    '\\boreolu\\b',
                    '\\borman\\ meyveli\\b',
                    '\\borman\\b',
                    '\\bsaat\\ dakikada\\b',
                    '\\bsaat\\b',
                    '\\bsaatte\\ geldi\\b',
                    '\\bsaatte\\b',
                    '\\bsipariş\\ gelmedi\\b',
                    '\\bsipariş\\ teslim\\b',
                    '\\bsipariş\\b',
                    '\\bsiparişi\\ geldi\\b',
                    '\\bsiparişi\\b',
                    '\\bsiparişim\\ teslim\\b',
                    '\\bsiparişim\\b',
                    '\\bsoğuk\\ geldi\\b',
                    '\\bsoğuk\\b',
                    '\\btavuk\\ ızgara\\b',
                    '\\btavuk\\b',
                    '\\btedlim\\ edilmedi\\b',
                    '\\btedlim\\b',
                    '\\bteslim\\ edildi\\b',
                    '\\bteslim\\ edilmedi\\b',
                    '\\bteslim\\b',
                    '\\burun\\ geldi\\b',
                    '\\burun\\b',
                    '\\byanlis\\ siparişi\\b',
                    '\\byanlis\\b',
                    '\\byanlıs\\ urun\\b',
                    '\\byanlıs\\b',
                    '\\byemek\\b',
                    '\\byok\\b',
                    '\\bçorba\\ soğuk\\b',
                    '\\bızgara\\ istedim\\b',
                    '\\bızgara\\b'],
 'teslimat_paketleme': ['\\bdeforme\\b',
                        '\\bdök(ül|ül)müş\\b',
                        '\\bezil(mi)?ş\\b',
                        '\\bkarışmış\\b',
                        '\\bpoşete dökülmüş\\b'],
 'teslimat_sure': ['\\b1 ?saat\\b',
                   '\\b2 ?saat\\b',
                   '\\b85 dakika\\b',
                   '\\b90 dakika\\b',
                   '\\b\\d+ ?(dk|dakika|saat)\\b',
                   '\\bbuz\\ gibi\\b',
                   '\\bbuz\\ gibiydi\\b',
                   '\\bbuz\\b',
                   '\\bdogrusu\\ tedlim\\b',
                   '\\bdogrusu\\b',
                   '\\bedildi\\ görünüyor\\b',
                   '\\bedildi\\b',
                   '\\bedilmedi\\b',
                   '\\bfalafel\\ geldi\\b',
                   '\\bfalafel\\b',
                   '\\bgeldi\\ dogrusu\\b',
                   '\\bgeldi\\b',
                   '\\bgelmedi\\b',
                   '\\bgeç geldi\\b',
                   '\\bgeç\\ geldi\\b',
                   '\\bgeç\\b',
                   '\\bgibi\\ geldi\\b',
                   '\\bgibi\\b',
                   '\\bhızlı\\ geldi\\b',
                   '\\bistedim\\ falafel\\b',
                   '\\bistedim\\ orman\\b',
                   '\\bistedim\\b',
                   '\\bkurye\\b',
                   '\\bmagnplya\\ istedim\\b',
                   '\\bmagnplya\\b',
                   '\\boreolu\\ magnplya\\b',
                   '\\boreolu\\b',
                   '\\borman\\ meyveli\\b',
                   '\\borman\\b',
                   '\\bsaat\\ dakikada\\b',
                   '\\bsaat\\b',
                   '\\bsaatte\\ geldi\\b',
                   '\\bsaatte\\b',
                   '\\bsipariş\\ gelmedi\\b',
                   '\\bsipariş\\ teslim\\b',
                   '\\bsipariş\\b',
                   '\\bsiparişi\\ geldi\\b',
                   '\\bsiparişi\\b',
                   '\\bsiparişim\\ teslim\\b',
                   '\\bsiparişim\\b',
                   '\\bsoğuk\\ geldi\\b',
                   '\\bsoğuk\\b',
                   '\\btavuk\\ ızgara\\b',
                   '\\btavuk\\b',
                   '\\btedlim\\ edilmedi\\b',
                   '\\btedlim\\b',
                   '\\bteslim\\ edildi\\b',
                   '\\bteslim\\ edilmedi\\b',
                   '\\bteslim\\b',
                   '\\burun\\ geldi\\b',
                   '\\burun\\b',
                   '\\buzun sürdü\\b',
                   '\\byanlis\\ siparişi\\b',
                   '\\byanlis\\b',
                   '\\byanlıs\\ urun\\b',
                   '\\byanlıs\\b',
                   '\\byavaş\\b',
                   '\\byemek\\b',
                   '\\byok\\b',
                   '\\bçorba\\ soğuk\\b',
                   '\\bızgara\\ istedim\\b',
                   '\\bızgara\\b'],
 'urun_notu': ['\\bacısız istedim\\b',
               '\\balerji(m|) var\\b',
               '\\bekstra\\b',
               '\\bgluten\\b',
               '\\bistemiyorum\\b',
               '\\blaktoz\\b',
               '\\bnot(lar)?(a|ı)? (dikkate|bakılmamış|okunmuyor)\\b',
               '\\bservis (istemiyorum|)\\b'],
 'yanlis_urun': ['\\b(şu|bu) (değil|degil)\\b',
                 '\\bfarklı (ürün|çorba|yemek)\\b',
                 '\\byanlış (ürün|sipariş)\\b',
                 '\\byerine\\b.+\\bgeldi\\b'],
 'Ödeme Yöntemi': [],
 'Öneri': [],
 'Ürün Notu': [],
 'İletişim': [],
 'Τeslimat': [],
 'Τeslimat ': []}\n\n#KW = {
    # Hijyen & Güven
    "hijyen_bozuk": [
        r"\bbozuk\b", r"\bekşi(miş|)\b", r"\bkok(u|uyordu|uyor)\b", r"\bçür(ük|ümüş)\b",
        r"\bküflü\b", r"\btarihi? geçmiş\b", r"\bzehirlend(im|ik)\b", r"\bmide (bulant|bozul)\w*",
        r"\bhastane(ye|ye gittim|lik)\b", r"\bbayat\b", r"\bpis\b", r"\bsağlık riski\b",
    ],
    "hijyen_yabanci": [
        r"\bsaç\b", r"\bkıl\b", r"\bböcek\b", r"\bplastik\b", r"\btaş\b", r"\btüy\b",
        r"\bçamur\b", r"\btoprak\b",
    ],
    "hijyen_pisirilmemis": [
        r"\bçiğ\b", r"\biçi (pespembe|pempe)\b", r"\biy(i|) pişmemi?ş\b", r"\bkanlı tavuk\b",
    ],
    "hijyen_saklama_isitma": [
        r"\bdünden kalm(ış|a)\b", r"\bbekle(mi)?ş\b", r"\bdefalarca ısıtılm(ış|a)\b",
        r"\bmikro ?dalga\b", r"\bdolapt(an|an çıkarmışlar)\b", r"\bendüstriyel\b", r"\bfabrikasyon\b",
    ],
    "hijyen_paket": [
        r"\bak(m|)ış\b", r"\bdök(ül|ülm)üş\b", r"\byağ içinde\b", r"\bmühür\b", r"\bıslak ambalaj\b",
    ],

    "eksik_dogrudan": [
        r"\beksik(ti|)\b", r"\bgelmedi\b", r"\byoktu\b", r"\bunutulmuş\b", r"\bkonmam(ış|ı)\b",
        r"\bteslim edilmedi\b", r"\bgönderilmemiş\b",
    ],
    "eksik_yanurun": [
        r"\bayran\b", r"\bkola\b", r"\blimonata\b", r"\bçatal\b", r"\bpeçete\b", r"\bsos\b", r"\bekmek\b",
        r"\btatlı\b", r"\bikram\b",
    ],

    # Yanlış Ürün
    "yanlis_urun": [
        r"\byanlış (ürün|sipariş)\b", r"\bfarklı (ürün|çorba|yemek)\b",
        r"\byerine\b.+\bgeldi\b", r"\b(şu|bu) (değil|degil)\b",
    ],

    "urun_notu": [
        r"\bnot(lar)?(a|ı)? (dikkate|bakılmamış|okunmuyor)\b",
        r"\bistemiyorum\b", r"\bekstra\b", r"\balerji(m|) var\b", r"\blaktoz\b", r"\bgluten\b",
        r"\bacısız istedim\b", r"\bservis (istemiyorum|)\b",
    ],

    "teslimat_sure": [
        r"\b\d+ ?(dk|dakika|saat)\b", r"\bgeç geldi\b", r"\b1 ?saat\b", r"\b2 ?saat\b",
        r"\b85 dakika\b", r"\b90 dakika\b", r"\buzun sürdü\b", r"\byavaş\b",
    ],
    "teslimat_gelmedi": [
        r"\bteslim (edildi gözüküyor|edildi yazıyor)\b", r"\bg(ə|e)lmedi\b", r"\biptal\b",
        r"\byanlış adrese\b", r"\bgüvenliğe\b", r"\bkurye aramadı\b",
    ],
    "teslimat_kurye": [r"\bkurye\b", r"\bkaba\b", r"\baramad(ı|ı)\b", r"\biletişim\b"],
    "teslimat_paketleme": [r"\bdök(ül|ül)müş\b", r"\bpoşete dökülmüş\b", r"\bkarışmış\b", r"\bezil(mi)?ş\b", r"\bdeforme\b"],

    "servis_seti": [r"\bçatal\b", r"\bbıçak\b", r"\bkaşık\b", r"\bpeçete\b", r"\btuz\b", r"\bkürdan\b", r"\bservis\b"],

    "porsiyon": [
        r"\bporsiyon( (çok )?küçük| az)\b", r"\baz(dı|)\b", r"\bdoyurmadı\b", r"\bkabın yarısı\b",
        r"\bgörseldeki kadar dolu değildi\b", r"\bbu fiyata (göre|)\b",
    ],
    "fiyat_porsiyon": [r"\bbu fiyata\b", r"\bparasına\b", r"\bfiyat( performans|)\b"],

    "kalite": [
        r"\bkalite(si)? (düşmüş|bozulmuş)\b", r"\bmalzemeler özensiz\b", r"\bözensiz\b",
        r"\bgörsel(le)? alakası yok\b", r"\bsunum\b", r"\bmarket ürünü\b", r"\b(fabrikasyon|endüstriyel)\b",
        r"\bher zamanki gibi değildi\b", r"\beski(t|)den (iyiydi|böyle değildi|bozmuşsunuz)\b",
        r"\bgörseller(i|) değiştirin\b", r"\bresim(le)? (alakası|fark)\b",
    ],
    "eski_deneyim": [r"\beskiden\b", r"\bönceden\b", r"\bher zaman\b", r"\bdaha önce\b", r"\bgünden güne\b", r"\bbu sefer\b", r"\bönceki sipariş(ler|)e\b"],

    "lezzet_olumsuz": [
        r"\btatsız\b", r"\blezzetsiz\b", r"\bhiç tad(ı|) (yok|yoktu)\b",
        r"\başırı (tuzlu|yağlı|acı)\b", r"\bçok (tuzlu|yağlı|acı)\b", r"\bbaharat(ı)? (yok|fazla)\b",
        r"\bhamur(gibi)?\b", r"\blastik gibi\b", r"\btaş gibi\b", r"\bkuru(ydu|)\b", r"\byanık\b",
        r"\bsevmedim\b", r"\bbeğenmedim\b",
    ],
    "lezzet_olumlu": [r"\blezzet(li| harika| efsane)\b", r"\bbayıld(ım|ık)\b", r"\bmükemmel\b", r"\bçok güzel\b", r"\bgayet güzel\b", r"\bşahane\b", r"\b10/10\b", r"\bolay(y|)\b"],
}

PRODUCTS = [
    ("ızgara tavuk|tavuk ızgara|ızgara", "Izgara Tavuk"),
    ("schnitzel|şinitzel", "Schnitzel"),
    ("köfte", "Köfte"),
    ("falafel", "Falafel"),
    ("somon", "Somon"),
    ("karides", "Karides"),
    ("noodle|nod(d|)le", "Noodle"),
    ("makarna|penne|fettucini|fettuccine|pesto|alfredo", "Makarna"),
    ("pilav|basmati", "Pilav/Basmati"),
    ("çorba|ezogelin|domates çorbası|brokoli çorbası|sebze çorbası|ayran aşı", "Çorba"),
    ("burger|hamburger", "Burger"),
    ("pişi|pişiler", "Pişi"),
    ("menemen", "Menemen"),
    ("humus", "Humus"),
    ("patates (kızartması|)", "Patates"),
    ("avokado|avacado", "Avokado"),
    ("yoğurt|yogurt", "Yoğurt"),
    ("brownie|cheesecake|magnolia|tatlı", "Tatlı"),
    ("limonata|kola|ayran|ice tea|fuse tea|cola", "İçecek"),
    ("wrap|tortilla", "Wrap/Tortilla"),
]

def extract_products(text):
    found = []
    for pat, name in PRODUCTS:
        if re.search(pat, text):
            found.append(name)
    top3 = list(dict.fromkeys(found))[:3]
    return ", ".join(top3) if top3 else ""

def _contains_any(text, patterns):
    return any(re.search(p, text) for p in patterns)

def kategorize(text):
    t = norm_ok(text)
    EVIDENCE = {
        "Hijyen & Güven": {
            "strong": KW["hijyen_bozuk"] + KW["hijyen_yabanci"] + KW["hijyen_pisirilmemis"],
            "weak":   KW["hijyen_saklama_isitma"] + KW["hijyen_paket"],
            "anti":   [], "min_score": 2,
        },
        "Yanlış Ürün": {"strong": KW["yanlis_urun"], "weak": [], "anti": [], "min_score": 1},
        "Eksik Ürün": {"strong": KW["eksik_dogrudan"], "weak": KW["eksik_yanurun"], "anti": [], "min_score": 1},
        "Ürün Notu":  {"strong": KW["urun_notu"], "weak": [], "anti": [], "min_score": 1},
        "Teslimat":   {"strong": KW["teslimat_gelmedi"] + KW["teslimat_kurye"], "weak": KW["teslimat_sure"] + KW["teslimat_paketleme"], "anti": [], "min_score": 1},
        "Servis Seti":{"strong": [r"\b(çatal|bıçak|kaşık|peçete|tuz|kürdan)\b.*\b(yok|gelmedi|eksik)\b"], "weak": KW["servis_seti"], "anti": [], "min_score": 1},
        "Porsiyon":   {"strong": KW["porsiyon"], "weak": KW["fiyat_porsiyon"], "anti": [], "min_score": 1},
        "Kalite":     {"strong": KW["kalite"], "weak": [r"\bgörsel(le)? alakası yok\b", r"\bfoto(ğraf|)taki gibi (değil|degil)\b", r"\bresim(le)? fark\b"], "anti": [], "min_score": 1},
        "Lezzet (Olumsuz)": {"strong": KW["lezzet_olumsuz"], "weak": [r"\bsoğuk(tu|)\b", r"\bkok(u|u var)\b"], "anti": [], "min_score": 1},
        "Lezzet (Olumlu)":  {"strong": KW["lezzet_olumlu"], "weak": [], "anti": KW["lezzet_olumsuz"], "min_score": 1},
    }
    scores, details = {}, {}
    for cat, sets in EVIDENCE.items():
        strong_hits = [p for p in sets["strong"] if re.search(p, t)]
        weak_hits   = [p for p in sets["weak"]   if re.search(p, t)]
        anti_hits   = [p for p in sets["anti"]   if re.search(p, t)]
        s = 2 * len(strong_hits) + 1 * len(weak_hits) - 2 * len(anti_hits)
        scores[cat] = s; details[cat] = {"strong": strong_hits, "weak": weak_hits, "anti": anti_hits}
    has_only_cold = bool(re.search(r"\bsoğuk(tu|)\b", t)) and not _contains_any(t, KW["lezzet_olumsuz"])
    if has_only_cold and (scores.get("Teslimat", 0) > 0):
        scores["Lezzet (Olumsuz)"] = 0
    cats = [cat for cat, s in scores.items() if s >= EVIDENCE[cat]["min_score"]]
    ozet, ekstra = [], []
    if scores.get("Hijyen & Güven", 0) >= EVIDENCE["Hijyen & Güven"]["min_score"]:
        if details["Hijyen & Güven"]["strong"]: ozet.append("Hijyen: güçlü sinyaller")
        if details["Hijyen & Güven"]["weak"]:   ozet.append("Hijyen: ikincil sinyaller")
    if scores.get("Teslimat", 0) >= 1:
        if details["Teslimat"]["weak"]:   ozet.append("Teslimat: süre/paketleme")
        if details["Teslimat"]["strong"]: ozet.append("Teslimat: kurye/gelmedi")
    if scores.get("Porsiyon", 0) >= 1: ozet.append("Porsiyon/azlık")
    if scores.get("Kalite", 0)   >= 1: ozet.append("Kalite/sunum/görsel fark")
    if scores.get("Lezzet (Olumsuz)", 0) >= 1: ozet.append("Lezzet olumsuz")
    if scores.get("Lezzet (Olumlu)", 0)  >= 1 and scores.get("Lezzet (Olumsuz)", 0) == 0: ozet.append("Lezzet olumlu")
    if scores.get("Ürün Notu", 0) >= 1: ozet.append("Not/alerji/özel istek")
    if scores.get("Yanlış Ürün", 0) >= 1: ozet.append("Yanlış ürün/çeşit")
    if scores.get("Eksik Ürün", 0) >= 1: ozet.append("Eksik ürün/yan ürün")
    if scores.get("Servis Seti", 0) >= 1: ozet.append("Servis seti eksik")
    if re.search(r"\beskiden\b|\bönceden\b|\bher zaman\b|\bdaha önce\b|\bgünden güne\b|\bbu sefer\b|\bönceki sipariş", t): ekstra.append("Eski Deneyim")
    if re.search(r"\bgörsel(le)? alakası yok\b|\bfoto(ğraf|)taki gibi (değil|degil)\b|\bresim(le)? fark\b", t): ekstra.append("Görsel Kalite")
    if re.search(r"\bkurye\b", t): ekstra.append("Kurye")
    if re.search(r"\balerji(m|) var\b|\blaktoz\b|\bgluten\b", t): ekstra.append("Alerji Notu")
    if re.search(r"\bikram\b|\bhediye\b|\bsürpriz\b", t): ekstra.append("İkram")
    if re.search(r"\bteslim (edildi gözüküyor|edildi yazıyor)\b|\bg(ə|e)lmedi\b", t) and "Kurye" not in ekstra: ekstra.append("Kurye")
    if not cats:
        cats = ["Diğer"]; ozet.append("Belirsiz ya da kategori eşiğini geçmeyen sinyaller")
    urun = extract_products(t)
    cats_str  = " + ".join(dict.fromkeys(cats))
    ozet_str  = "; ".join(dict.fromkeys(ozet))
    ekstra_str= "; ".join(dict.fromkeys(ekstra))
    return cats_str, ozet_str, ekstra_str, urun

def load_kw_map(df: pd.DataFrame, name_col: str, kw_col: str):
    items = []
    for _, row in df.iterrows():
        label = str(row.get(name_col, "")).strip()
        kws_raw = row.get(kw_col, "")
        kws = str(kws_raw).split("|") if pd.notna(kws_raw) else []
        kws = [normalize(k) for k in kws if k and normalize(k)]
        if label and kws:
            items.append((label, kws))
    return items

def find_matches(comment_norm: str, kw_map, threshold=85):
    found_labels, matched_detail = set(), {}
    for label, kws in kw_map:
        for kw in kws:
            score = 100 if kw and kw in comment_norm else fuzz.token_set_ratio(kw, comment_norm)
            if score >= threshold:
                found_labels.add(label)
                matched_detail.setdefault(label, {})
                matched_detail[label][kw] = max(matched_detail[label].get(kw, 0), score)
    return found_labels, matched_detail

def explode_counts(series: pd.Series) -> pd.DataFrame:
    vals = []
    for s in series.fillna(""):
        if not s: continue
        vals.extend([v.strip() for v in s.split(";") if v.strip()])
    if not vals: return pd.DataFrame({"label": [], "count": []})
    return pd.Series(vals).value_counts().rename_axis("label").reset_index(name="count")

def process_csv_mode(comments_df, prod_df, cat_df, threshold=85):
    comments_df = comments_df.copy()
    comments_df["comment"] = comments_df["comment"].astype(str)
    comments_df["comment_norm"] = comments_df["comment"].apply(normalize)
    prod_map = load_kw_map(prod_df, "product_name", "keywords")
    cat_map  = load_kw_map(cat_df,  "category_name", "keywords")
    rows = []
    for _, row in comments_df.iterrows():
        cid = row.get("id", "")
        comment = row.get("comment", "")
        c_norm = row.get("comment_norm", "")
        prod_labels, prod_detail = find_matches(c_norm, prod_map, threshold=threshold)
        cat_labels, cat_detail   = find_matches(c_norm, cat_map, threshold=threshold)
        rows.append({
            "id": cid, "comment": comment,
            "matched_products": "; ".join(sorted(prod_labels)) if prod_labels else "",
            "matched_categories": "; ".join(sorted(cat_labels)) if cat_labels else "",
            "product_match_detail": json.dumps(prod_detail, ensure_ascii=False),
            "category_match_detail": json.dumps(cat_detail, ensure_ascii=False),
        })
    out_df = pd.DataFrame(rows)
    return out_df, explode_counts(out_df["matched_products"]), explode_counts(out_df["matched_categories"])

STOPWORDS = set("""
ve veya ya da ama fakat çünkü ile için ki mi mı mu mü ben sen o biz siz onlar bir iki üç çok az daha hem de
bu şu o da şu da
""".split())

def simple_clean(s: str) -> str:
    s = str(s)
    s = s.lower()
    s = re.sub(r"[^\wşşıiççoöüğ ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def diacritics_var(s: str) -> str:
    tr_map = str.maketrans("şğıüöç", "sgiuoc")
    return s.translate(tr_map)

def build_categories_from_keyword_xlsx(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if str(c).strip().lower() not in ["ürünler","urunler","products","product","ürün","urun"]]
    rows = []
    for c in cols:
        vals = [simple_clean(x) for x in df[c].dropna().astype(str).tolist() if str(x).strip()]
        vals = list({v for v in vals if v not in STOPWORDS and len(v) > 1})
        if not vals: 
            continue
        aug = []
        for v in vals:
            aug.append(v)
            d = diacritics_var(v)
            if d != v: aug.append(d)
        kw = "|".join(sorted(set(aug)))
        rows.append({"category_name": str(c).strip(), "keywords": kw})
    return pd.DataFrame(rows)

def build_products_from_keyword_xlsx(df: pd.DataFrame) -> pd.DataFrame:
    prod_col = None
    for name in df.columns:
        if str(name).strip().lower() in ["ürünler","urunler","product","products","ürün","urun"]:
            prod_col = name; break
    if prod_col is None:
        return pd.DataFrame(columns=["product_name","keywords"])
    prods = [str(x).strip() for x in df[prod_col].dropna().tolist() if str(x).strip()]
    uniq = list(dict.fromkeys(prods))
    rows = []
    for p in uniq:
        base = simple_clean(p)
        bits = set([base, diacritics_var(base)])
        tokens = [t for t in base.split() if t not in STOPWORDS and len(t) > 1]
        bits.update(tokens)
        kw = "|".join(sorted(bits))
        rows.append({"product_name": p, "keywords": kw})
    return pd.DataFrame(rows)

def mine_new_tokens_from_comments(comments_df: pd.DataFrame, known_words: set, topn=100, min_freq=3) -> pd.DataFrame:
    if "Yorum" in comments_df.columns:
        texts = comments_df["Yorum"].dropna().astype(str).tolist()
    elif "comment" in comments_df.columns:
        texts = comments_df["comment"].dropna().astype(str).tolist()
    else:
        texts = comments_df.iloc[:,0].dropna().astype(str).tolist()
    bag = []
    for t in texts:
        t = simple_clean(t)
        bag.extend([w for w in t.split() if w not in STOPWORDS and len(w) > 2])
    ctr = Counter(bag)
    cand = [(w, c) for w, c in ctr.items() if w not in known_words and c >= min_freq]
    cand = sorted(cand, key=lambda x: x[1], reverse=True)[:topn]
    return pd.DataFrame(cand, columns=["token","freq"])

def bigrams(tokens):
    a = iter(tokens)
    b = iter(tokens)
    next(b, None)
    return list(zip(a, b))

def augment_kw_from_labeled(df: pd.DataFrame, kw_dict: dict, top_uni=15, top_bi=15, min_len=3):
    # sütun bul
    comment_col = None; target_col = None
    for c in df.columns:
        lc = str(c).lower()
        if comment_col is None and any(x in lc for x in ["yorum","comment","metin","text"]):
            comment_col = c
        if target_col is None and any(x in lc for x in ["kategori","category","etiket","label","target"]):
            target_col = c
    if comment_col is None or target_col is None:
        raise ValueError("Labeled CSV içinde 'yorum' ve 'kategori' sütunları bulunmalı.")

    stop = STOPWORDS
    per_cat_uni = defaultdict(Counter)
    per_cat_bi = defaultdict(Counter)

    for _, row in df.iterrows():
        t = simple_clean(row[comment_col])
        toks = [w for w in t.split() if len(w) >= min_len and w not in stop]
        for w in toks:
            per_cat_uni[row[target_col]][w] += 1
        for a,b in bigrams(toks):
            per_cat_bi[row[target_col]][f"{a} {b}"] += 1

    mapping = {
        "Hijyen": ["Hijyen & Güven"],
        "Güven": ["Hijyen & Güven"],
        "Eksik": ["Eksik Ürün"],
        "Yanlış": ["Yanlış Ürün"],
        "Not": ["Ürün Notu"],
        "Teslimat": ["Teslimat"],
        "Porsiyon": ["Porsiyon"],
        "Kalite": ["Kalite"],
        "Lezzet Olumsuz": ["Lezzet (Olumsuz)"],
        "Lezzet Olumlu": ["Lezzet (Olumlu)"],
        "Servis": ["Servis Seti"],
    }

    def pick_bucket(cat_name):
        ln = cat_name.lower()
        for key, buckets in mapping.items():
            if key.lower() in ln:
                return buckets[0]
        # fallback: lezzet/teslimat/hijyen anahtarlarına bak
        if "hijyen" in ln or "güven" in ln: return "Hijyen & Güven"
        if "eksik" in ln: return "Eksik Ürün"
        if "yanlış" in ln: return "Yanlış Ürün"
        if "teslimat" in ln or "kurye" in ln: return "Teslimat"
        if "porsiyon" in ln: return "Porsiyon"
        if "kalite" in ln or "görsel" in ln: return "Kalite"
        if "olumsuz" in ln: return "Lezzet (Olumsuz)"
        if "olumlu" in ln: return "Lezzet (Olumlu)"
        if "servis" in ln: return "Servis Seti"
        return None

    # augment
    added = defaultdict(list)
    for raw_cat in per_cat_uni.keys():
        bucket = pick_bucket(raw_cat) or raw_cat  # hiçbiri değilse orijinalini kullan
        if bucket not in kw_dict:
            # yeni bir “weak” grubu oluştur
            kw_dict[bucket] = []
        uni = [w for w,_ in per_cat_uni[raw_cat].most_common(top_uni)]
        bi  = [w for w,_ in per_cat_bi[raw_cat].most_common(top_bi)]
        # regexleştirme: kelime sınırları
        def rexify(x): return r"\b" + re.escape(x) + r"\b"
        candidates = [*map(rexify, bi), *map(rexify, uni)]
        # ekle
        # Heuristic: Lezzet/Hijyen/Eksik gibi ana gruplarda "weak" listelerine eklemesi için, ilgili KW listelerine push
        if bucket == "Lezzet (Olumsuz)":
            kw_dict["lezzet_olumsuz"].extend(candidates)
            added[bucket].extend(candidates)
        elif bucket == "Lezzet (Olumlu)":
            kw_dict["lezzet_olumlu"].extend(candidates)
            added[bucket].extend(candidates)
        elif bucket == "Hijyen & Güven":
            kw_dict["hijyen_bozuk"].extend(candidates)  # güçlüye yaz
            added[bucket].extend(candidates)
        elif bucket == "Eksik Ürün":
            kw_dict["eksik_dogrudan"].extend(candidates)
            added[bucket].extend(candidates)
        elif bucket == "Yanlış Ürün":
            kw_dict["yanlis_urun"].extend(candidates)
            added[bucket].extend(candidates)
        elif bucket == "Teslimat":
            kw_dict["teslimat_sure"].extend(candidates)  # bir kısmı süre/paket olabilir
            kw_dict["teslimat_kurye"].extend(candidates)
            added[bucket].extend(candidates)
        elif bucket == "Porsiyon":
            kw_dict["porsiyon"].extend(candidates)
            added[bucket].extend(candidates)
        elif bucket == "Kalite":
            kw_dict["kalite"].extend(candidates)
            added[bucket].extend(candidates)
        elif bucket == "Servis Seti":
            kw_dict["servis_seti"].extend(candidates)
            added[bucket].extend(candidates)
        else:
            kw_dict.setdefault("genel", []).extend(candidates)
            added[bucket].extend(candidates)

    for k in kw_dict.keys():
        if isinstance(kw_dict[k], list):
            kw_dict[k] = sorted(list(dict.fromkeys(kw_dict[k])))
    return kw_dict, added

st.set_page_config(page_title="One App V2 — Patched", layout="wide")
st.title("One App V2 — Patched (Keyword Trainer ile)")

excel_tab, csv_tab, kw_tab, trainer_tab = st.tabs(["Excel (Kural Seti)", "CSV (Anahtar Kelime)", "Keyword Builder", "Trainer (Labeled CSV)"])

with excel_tab:
    st.subheader("Excel dosyası (.xlsx) yükleyin")

    def _best_comments_sheet(xls: pd.ExcelFile) -> str:
        names = xls.sheet_names
        if len(names) == 1: return names[0]
        for n in names:
            if "yorum" in n.lower(): return n
        for n in names:
            try:
                df_head = pd.read_excel(xls, sheet_name=n, nrows=3)
                if any("yorum" in str(c).lower() for c in df_head.columns):
                    return n
            except Exception:
                pass
        return names[1] if len(names) >= 2 else names[0]

    def process_excel_rule_mode(xlsx_bytes: bytes):
        xls = pd.ExcelFile(io.BytesIO(xlsx_bytes))
        names = xls.sheet_names
        comments_sheet = _best_comments_sheet(xls)
        rules_sheet = None
        for n in names:
            if "kural" in n.lower():
                rules_sheet = n; break
        df_rules = pd.read_excel(xls, sheet_name=rules_sheet) if rules_sheet else pd.DataFrame({
            "Kategori Adı": ["(Bilgi) Kurallar koda gömülüdür"],
            "Örnek Anahtarlar / Regex": ["Bu sayfa yalnızca dokümantasyon içindir."],
            "Açıklama": [""],
        })
        df = pd.read_excel(xls, sheet_name=comments_sheet)

        col_map_candidates = {
            'A': ['No','Sıra','Özel Sıralama No','ID','Numara','No.'],
            'B': ['Yorum','Yorum Metni','Review','Text'],
            'C': ['Kategori','Yorum Kategorisi','Category'],
            'D': ['Ürün','Yorumda Geçen Ürün','Product'],
            'E': ['Özet Not','Özet','Summary'],
            'F': ['Ekstra Not','Ekstra','Notes'],
        }
        def _norm(s: str) -> str:
            if not isinstance(s, str): return ""
            return re.sub(r"\s+", " ", s.lower()).strip()
        def find_col(df_cols, wanted_list):
            for w in wanted_list:
                for c in df_cols:
                    if _norm(c) == _norm(w):
                        return c
            return None

        col_map = {k: find_col(df.columns, v) for k, v in col_map_candidates.items()}
        if col_map['A'] is None or col_map['B'] is None:
            raise ValueError("En azından 'No' ve 'Yorum' sütunları bulunamadı.")

        defaults = {'C':'Kategori','D':'Yorumda Geçen Ürün','E':'Özet Not','F':'Ekstra Not'}
        for key in ['C','D','E','F']:
            if col_map[key] is None:
                new_name = defaults[key]
                df[new_name] = ""
                col_map[key] = new_name

        for idx, row in df.iterrows():
            yorum = row[col_map['B']]
            cats, ozet, ekstra, urun = kategorize(yorum)
            df.at[idx, col_map['C']] = cats
            df.at[idx, col_map['D']] = urun
            df.at[idx, col_map['E']] = ozet
            df.at[idx, col_map['F']] = ekstra

        out_buf = io.BytesIO()
        with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
            df_rules.to_excel(writer, sheet_name="Kural Setleri", index=False)
            df.to_excel(writer, sheet_name="Yorumlar", index=False)
        out_buf.seek(0)
        return out_buf, df.head(10)

    xfile = st.file_uploader("Excel dosyası (.xlsx)", type=["xlsx"], key="xlsx")
    if xfile is not None:
        try:
            data = xfile.read()
            out_buf, preview_df = process_excel_rule_mode(data)
            st.markdown("**Önizleme (ilk 10 satır):**")
            st.dataframe(preview_df, use_container_width=True, hide_index=True)
            st.download_button("💾 Excel çıktısını indir", data=out_buf, file_name="OneAppV2_output.xlsx")
        except Exception as e:
            st.error(f"Hata: {e}")
    else:
        st.info("Lütfen Excel dosyasını seçin.")

with csv_tab:
    st.subheader("CSV Modu")
    c1, c2, c3 = st.columns(3)
    with c1: f_comments = st.file_uploader("comments.csv", type=["csv"], key="cmt")
    with c2: f_products = st.file_uploader("products.csv", type=["csv"], key="prd")
    with c3: f_categories = st.file_uploader("categories.csv", type=["csv"], key="cat")
    threshold = st.slider("Bulanık Eşik (0-100)", 60, 100, 85, 1, key="thr")
    show_details = st.checkbox("Detay kolonlarını göster (JSON)", False, key="det")

    if all([f_comments, f_products, f_categories]):
        try:
            raw_comments = read_csv_smart(f_comments)
            raw_comments = split_id_comment_if_single_col(raw_comments)
            raw_products = read_csv_smart(f_products)
            raw_categories = read_csv_smart(f_categories)

            comments_df = try_map_columns(raw_comments, COMMENTS_MAP)
            products_df = try_map_columns(raw_products, PRODUCTS_MAP)
            categories_df = try_map_columns(raw_categories, CATEGORIES_MAP)

            def need_manual(df, req): return any(c not in df.columns for c in req)
            if need_manual(comments_df, ["id","comment"]):
                tmp = manual_map_ui(raw_comments, ["id","comment"], "comments")
                if tmp is not None: comments_df = tmp
            if need_manual(products_df, ["product_name","keywords"]):
                tmp = manual_map_ui(raw_products, ["product_name","keywords"], "products")
                if tmp is not None: products_df = tmp
            if need_manual(categories_df, ["category_name","keywords"]):
                tmp = manual_map_ui(raw_categories, ["category_name","keywords"], "categories")
                if tmp is not None: categories_df = tmp

            missing = []
            for need, df, cols in [
                ("comments.csv", comments_df, ["id","comment"]),
                ("products.csv", products_df, ["product_name","keywords"]),
                ("categories.csv", categories_df, ["category_name","keywords"]),
            ]:
                for c in cols:
                    if c not in df.columns: missing.append(f"{need} → eksik sütun: {c}")
            if missing:
                st.error("\\n".join(missing))
            else:
                if st.button("🚀 Çalıştır", key="run_csv"):
                    with st.spinner("İşleniyor..."):
                        results_df, product_counts, category_counts = process_csv_mode(
                            comments_df, products_df, categories_df, threshold=threshold
                        )
                    st.success("Tamamlandı!")
                    view_df = results_df.copy()
                    if not show_details:
                        view_df = view_df.drop(columns=["product_match_detail","category_match_detail"], errors="ignore")
                    st.markdown("### 🔎 Sonuçlar")
                    st.dataframe(view_df, use_container_width=True, hide_index=True)
                    st.markdown("### 📊 Ürün Sayımları")
                    st.dataframe(product_counts, use_container_width=True, hide_index=True)
                    st.markdown("### 🏷️ Kategori Sayımları")
                    st.dataframe(category_counts, use_container_width=True, hide_index=True)
                    out_buf = io.BytesIO()
                    with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
                        results_df.to_excel(writer, sheet_name="results", index=False)
                        product_counts.to_excel(writer, sheet_name="product_counts", index=False)
                        category_counts.to_excel(writer, sheet_name="category_counts", index=False)
                    out_buf.seek(0)
                    st.download_button("💾 Excel çıktısını indir", out_buf, "results.csvmode.xlsx")
        except Exception as e:
            st.error(f"Hata: {e}")
    else:
        st.info("Lütfen üç CSV dosyasını da yükleyin.")

with kw_tab:
    st.subheader("Keyword.xlsx → categories/products üret")
    kfile = st.file_uploader("Keyword.xlsx", type=["xlsx"], key="kwxls")
    cfile = st.file_uploader("İsteğe bağlı: yorum CSV", type=["csv"], key="kwcmt")
    if kfile is not None:
        try:
            kbytes = kfile.read()
            kdf = pd.read_excel(io.BytesIO(kbytes))
            cat_df = build_categories_from_keyword_xlsx(kdf)
            prod_df = build_products_from_keyword_xlsx(kdf)

            st.markdown("**Kategoriler (ilk 10):**"); st.dataframe(cat_df.head(10), use_container_width=True, hide_index=True)
            st.markdown("**Ürünler (ilk 10):**");    st.dataframe(prod_df.head(10), use_container_width=True, hide_index=True)

            sugg_df = pd.DataFrame(columns=["token","freq"])
            if cfile is not None:
                c_raw = read_csv_smart(cfile)
                known = set()
                if not cat_df.empty: known.update(" ".join(cat_df["keywords"].tolist()).split("|"))
                if not prod_df.empty: known.update(" ".join(prod_df["keywords"].tolist()).split("|"))
                sugg_df = mine_new_tokens_from_comments(c_raw, known_words=known, topn=120, min_freq=3)
                if not sugg_df.empty:
                    st.markdown("**Yorumlardan önerilen yeni kelimeler (ilk 30):**")
                    st.dataframe(sugg_df.head(30), use_container_width=True, hide_index=True)

            out_buf_zip = io.BytesIO()
            with pd.ExcelWriter(out_buf_zip, engine="openpyxl") as writer:
                cat_df.to_excel(writer, sheet_name="categories", index=False)
                prod_df.to_excel(writer, sheet_name="products", index=False)
                if not sugg_df.empty:
                    sugg_df.to_excel(writer, sheet_name="suggested_from_comments", index=False)
            out_buf_zip.seek(0)
            st.download_button("💾 Keyword_Outputs.xlsx indir", out_buf_zip, "Keyword_Outputs.xlsx")
        except Exception as e:
            st.error(f"Hata: {e}")
    else:
        st.info("Keyword.xlsx yükleyin.")

with trainer_tab:
    st.subheader("Labeled CSV → KW sözlüğünü otomatik genişlet")
    tfile = st.file_uploader("Labeled CSV (yorum + doğru kategori)", type=["csv"], key="trainer_csv")
    if tfile is not None:
        try:
            tdf = read_csv_smart(tfile)
            st.markdown("**Önizleme (ilk 10):**")
            st.dataframe(tdf.head(10), use_container_width=True, hide_index=True)
            if st.button("⚙️ KW Sözlüğünü Genişlet"):
                new_kw, added = augment_kw_from_labeled(tdf, kw_dict={k: v[:] if isinstance(v, list) else v for k,v in KW.items()})
                st.success("KW sözlüğü, labeled CSV'ye göre genişletildi.")
                # Rapor
                rep_rows = []
                for cat, pats in added.items():
                    rep_rows.append({"bucket": cat, "added_count": len(pats)})
                rep = pd.DataFrame(rep_rows).sort_values("added_count", ascending=False)
                st.markdown("**Eklenen Kalıp Sayıları:**")
                st.dataframe(rep, use_container_width=True, hide_index=True)

                # Patch'li app'yi indirme
                # KW'yi python dosyası içine gömmek için string üret
                import pprint
                kw_py = "KW = " + pprint.pformat(new_kw, width=100, compact=False) + "\\n"
                # Orijinal dosyanın başındaki KW tanımını bulup değiştirmek yerine, bu patched dosyada KW'yi overwrite edeceğiz:
                patched_path = Path("app_patched_trained.py")
                with open(patched_path, "w", encoding="utf-8") as f:
                    f.write("# Patched & Trained app — KW sözlüğü güncellenmiş\\n")
                    f.write(open(__file__, "r", encoding="utf-8").read().replace("KW = {", kw_py + "\\n#KW = {", 1))
                st.download_button("⬇️ Güncellenmiş Uygulamayı İndir (app_patched_trained.py)",
                                   data=open(patched_path, "rb").read(),
                                   file_name="app_patched_trained.py")
        except Exception as e:
            st.error(f"Hata: {e}")
    else:
        st.info("Yorum + doğru kategori içeren CSV yükleyin ve 'KW Sözlüğünü Genişlet'e basın.")
