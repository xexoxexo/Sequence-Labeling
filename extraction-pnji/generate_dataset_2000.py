# -*- coding: utf-8 -*-
r"""
Generator & Updater Dataset Event Extraction Cerita Panji (2.000 Kalimat · Kaya Multi-Event · 100% Lore-Accurate)
=================================================================================================================
Dirancang khusus agar pada pembagian Stratified 70% Train (1.400) / 15% Validation (300) / 15% Test (300):
- Total kalimat         : 2.000 kalimat unik (40 doc_id x 50 kalimat)
- Total event (trigger) : ~3.440 event (~1,72 event/kalimat)
- Support Trigger Test  : ~515 event pada Test Set (300 kalimat), memenuhi target support 500-an!
- Validasi BIO          : 0 conversion warnings & 0 BIO span conflicts.

Cara pakai lokal:
    python generate_dataset_2000.py
    python generate_dataset_2000.py --uri "mongodb+srv://..." --seed
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
TOKEN_RE = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text)


def find_all(tokens: Sequence[str], phrase: Sequence[str]) -> List[int]:
    n = len(phrase)
    if n == 0:
        return []
    low = [t.lower() for t in tokens]
    ph = [t.lower() for t in phrase]
    return [i for i in range(len(tokens) - n + 1) if low[i : i + n] == ph]


def spans_to_bio(n: int, spans: Sequence[Tuple[str, int, int]]) -> Tuple[List[str], int]:
    tags = ["O"] * n
    conflicts = 0
    for lab, s, e in sorted(spans, key=lambda x: (x[1], -(x[2] - x[1]))):
        if any(t != "O" for t in tags[s:e]):
            conflicts += 1
            continue
        tags[s] = f"B-{lab}"
        for j in range(s + 1, e):
            tags[j] = f"I-{lab}"
    return tags, conflicts


def validate_example(ex: Dict[str, Any]) -> Tuple[List[str], int]:
    tokens = tokenize(ex["text"])
    warns: List[str] = []
    conflicts_total = 0
    used = set()
    trig_spans: List[Tuple[str, int, int]] = []
    for ev in ex.get("events", []):
        trig = tokenize(ev["trigger"])
        cands = [s for s in find_all(tokens, trig) if s not in used]
        if not cands:
            warns.append(f"trigger '{ev['trigger']}' tidak ditemukan di: {ex['text']}")
            continue
        ts = cands[0]
        te = ts + len(trig)
        used.add(ts)
        trig_spans.append((ev["event_type"], ts, te))
        arg_spans: List[Tuple[str, int, int]] = []
        for a in ev.get("arguments", []):
            ph = tokenize(a["text"])
            c = find_all(tokens, ph)
            if not c:
                warns.append(f"argumen '{a['text']}' tidak ditemukan di: {ex['text']}")
                continue
            s = min(c, key=lambda x: abs(x - ts))
            e = s + len(ph)
            if s < te and e > ts:
                warns.append(f"argumen '{a['text']}' menimpa trigger '{ev['trigger']}' di: {ex['text']}")
                continue
            arg_spans.append((a["role"], s, e))
        _, c_arg = spans_to_bio(len(tokens), arg_spans)
        conflicts_total += c_arg
    _, c_trig = spans_to_bio(len(tokens), trig_spans)
    conflicts_total += c_trig
    return warns, conflicts_total


def E(trigger: str, etype: str, args: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    return {
        "trigger": trigger,
        "event_type": etype,
        "arguments": [{"text": t, "role": r} for t, r in args],
    }


def cap_first(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


def make_row(doc_id: str, text: str, events: List[Dict[str, Any]]) -> Dict[str, Any]:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = cap_first(text)
    fixed_events = []
    for ev in events:
        new_args = []
        for a in ev["arguments"]:
            atxt = a["text"]
            if text.lower().startswith(atxt.lower()):
                atxt = text[: len(atxt)]
            new_args.append({"text": atxt, "role": a["role"]})
        fixed_events.append(
            {
                "trigger": ev["trigger"],
                "event_type": ev["event_type"],
                "arguments": new_args,
            }
        )
    return {"doc_id": doc_id, "text": text, "events": fixed_events}


# ============================================================================
# 1. KALIMAT HANDCRAFTED KANONIKAL (10 LAKON PANJI x 4 BABAK = 40 DOC_ID)
# ============================================================================

HANDCRAFTED: List[Tuple[str, str, List[Dict[str, Any]]]] = [
    ("panji_semirang_01", "Prabu Lembu Amiluhur dari Kerajaan Kuripan meminang Galuh Candrakirana untuk putra mahkotanya.",
     [E("meminang", "MARRIAGE_RELATION", [("Prabu Lembu Amiluhur", "Agent"), ("Kerajaan Kuripan", "Source"), ("Galuh Candrakirana", "Patient")])]),
    ("panji_semirang_01", "Raja Daha menyambut utusan dari Kuripan dengan penuh sukacita di balairung istana.",
     [E("menyambut", "MEETING", [("Raja Daha", "Agent"), ("utusan dari Kuripan", "Patient"), ("balairung istana", "Location")])]),
    ("panji_semirang_01", "Galuh Candrakirana dan Raden Inu Kertapati akhirnya bertunangan atas restu kedua raja.",
     [E("bertunangan", "MARRIAGE_RELATION", [("Galuh Candrakirana", "Agent"), ("Raden Inu Kertapati", "Patient")])]),
    ("panji_semirang_01", "Paduka Liku merasa sangat marah karena Galuh Ajeng tidak dipilih sebagai tunangan pangeran Kuripan.",
     [E("marah", "EMOTION_STATE", [("Paduka Liku", "Agent")])]),
    ("panji_semirang_01", "Di keputren Daha, Paduka Liku membisikkan rencana jahat kepada dayang kepercayaannya pada tengah malam.",
     [E("membisikkan", "COMMUNICATION", [("keputren Daha", "Location"), ("Paduka Liku", "Agent"), ("rencana jahat", "Theme"), ("dayang kepercayaannya", "Recipient"), ("tengah malam", "Time")])]),
    ("panji_semirang_01", "Pada malam yang sunyi, Paduka Liku mencampurkan racun ke dalam santapan Permaisuri Daha.",
     [E("mencampurkan", "CONFLICT", [("malam yang sunyi", "Time"), ("Paduka Liku", "Agent"), ("racun", "Instrument"), ("Permaisuri Daha", "Patient")])]),
    ("panji_semirang_01", "Galuh Candrakirana sangat berduka setelah wafatnya sang ibunda di Keraton Daha.",
     [E("berduka", "EMOTION_STATE", [("Galuh Candrakirana", "Agent"), ("Keraton Daha", "Location")])]),
    ("panji_semirang_01", "Keesokan harinya, Paduka Liku memfitnah Galuh Candrakirana di hadapan Raja Daha.",
     [E("memfitnah", "CONFLICT", [("Keesokan harinya", "Time"), ("Paduka Liku", "Agent"), ("Galuh Candrakirana", "Patient")])]),

    ("panji_semirang_02", "Karena tidak tahan menanggung siksaan Paduka Liku, Galuh Candrakirana melarikan diri dari Keraton Daha bersama para inang setianya.",
     [E("melarikan diri", "MOVEMENT", [("Galuh Candrakirana", "Agent"), ("Keraton Daha", "Source")])]),
    ("panji_semirang_02", "Di tepi hutan belantara, Galuh Candrakirana memotong rambutnya dan menyamar sebagai kesatria muda bernama Panji Semirang.",
     [E("menyamar", "DISGUISE", [("tepi hutan belantara", "Location"), ("Galuh Candrakirana", "Agent"), ("Panji Semirang", "Theme")])]),
    ("panji_semirang_02", "Putri Daha itu berganti nama menjadi Panji Semirang agar tidak dikenali oleh mata-mata istana.",
     [E("berganti nama", "DISGUISE", [("Putri Daha itu", "Agent"), ("Panji Semirang", "Theme")])]),
    ("panji_semirang_02", "Panji Semirang memimpin para pengikutnya menuju negeri Asmarantaka untuk membangun pertahanan baru.",
     [E("menuju", "MOVEMENT", [("Panji Semirang", "Agent"), ("negeri Asmarantaka", "Destination"), ("membangun pertahanan baru", "Purpose")])]),
    ("panji_semirang_02", "Sementara itu, Raden Inu Kertapati berangkat dari Kuripan ke Daha dengan membawa persembahan pernikahan.",
     [E("berangkat", "MOVEMENT", [("Raden Inu Kertapati", "Agent"), ("Kuripan", "Source"), ("Daha", "Destination"), ("persembahan pernikahan", "Theme")])]),
    ("panji_semirang_02", "Di tengah perjalanan, rombongan Raden Inu Kertapati dihadang oleh pasukan Panji Semirang di perbatasan Asmarantaka.",
     [E("dihadang", "CONFLICT", [("rombongan Raden Inu Kertapati", "Patient"), ("pasukan Panji Semirang", "Agent"), ("perbatasan Asmarantaka", "Location")])]),
    ("panji_semirang_02", "Panji Semirang mengutus pengawalnya untuk menyerahkan kembali harta rampasan kepada Raden Inu Kertapati.",
     [E("mengutus", "COMMUNICATION", [("Panji Semirang", "Agent"), ("pengawalnya", "Recipient"), ("menyerahkan kembali harta rampasan kepada Raden Inu Kertapati", "Purpose")])]),

    ("panji_semirang_03", "Setibanya di Daha, Raden Inu Kertapati terkejut dan cemas karena tidak menjumpai Galuh Candrakirana.",
     [E("cemas", "EMOTION_STATE", [("Daha", "Location"), ("Raden Inu Kertapati", "Agent")]),
      E("menjumpai", "MEETING", [("Raden Inu Kertapati", "Agent"), ("Galuh Candrakirana", "Patient")])]),
    ("panji_semirang_03", "Raja Daha memerintahkan para senapati untuk mencari keberadaan Galuh Candrakirana di seluruh penjuru negeri.",
     [E("memerintahkan", "COMMAND_ORDER", [("Raja Daha", "Agent"), ("para senapati", "Recipient"), ("mencari keberadaan Galuh Candrakirana", "Purpose")]),
      E("mencari", "SEARCH", [("para senapati", "Agent"), ("Galuh Candrakirana", "Theme"), ("seluruh penjuru negeri", "Location")])]),
    ("panji_semirang_03", "Raden Inu Kertapati meninggalkan istana Daha pada dini hari untuk menelusuri jejak tunangannya hingga ke Gegelang.",
     [E("meninggalkan", "MOVEMENT", [("Raden Inu Kertapati", "Agent"), ("istana Daha", "Source"), ("dini hari", "Time"), ("menelusuri jejak tunangannya", "Purpose")]),
      E("menelusuri", "SEARCH", [("Raden Inu Kertapati", "Agent"), ("jejak tunangannya", "Theme"), ("Gegelang", "Destination")])]),
    ("panji_semirang_03", "Di Kerajaan Gegelang, Raden Inu Kertapati menyamar sebagai pengembara bernama Panji Jayeng Kesuma.",
     [E("menyamar", "DISGUISE", [("Kerajaan Gegelang", "Location"), ("Raden Inu Kertapati", "Agent"), ("Panji Jayeng Kesuma", "Theme")])]),
    ("panji_semirang_03", "Pasukan Raja Mataun menyerbu perbatasan Gegelang dengan persenjataan lengkap pada pagi hari.",
     [E("menyerbu", "CONFLICT", [("Pasukan Raja Mataun", "Agent"), ("perbatasan Gegelang", "Destination"), ("persenjataan lengkap", "Instrument"), ("pagi hari", "Time")])]),
    ("panji_semirang_03", "Panji Jayeng Kesuma bersama pasukan Gegelang melawan serangan prajurit Raja Mataun di medan laga.",
     [E("melawan", "CONFLICT", [("Panji Jayeng Kesuma", "Agent"), ("serangan prajurit Raja Mataun", "Patient"), ("medan laga", "Location")])]),

    ("panji_semirang_04", "Pada malam perjamuan di Keraton Gegelang, Raden Inu Kertapati mengenali suara merdu Panji Semirang sebagai Galuh Candrakirana.",
     [E("mengenali", "DISCOVERY", [("malam perjamuan", "Time"), ("Keraton Gegelang", "Location"), ("Raden Inu Kertapati", "Agent"), ("Galuh Candrakirana", "Theme")])]),
    ("panji_semirang_04", "Galuh Candrakirana mengaku kepada Raden Inu Kertapati bahwa ia terpaksa menyamar demi menghindari kekejaman Paduka Liku.",
     [E("mengaku", "DISGUISE", [("Galuh Candrakirana", "Agent"), ("Raden Inu Kertapati", "Recipient")]),
      E("menyamar", "DISGUISE", [("Galuh Candrakirana", "Agent")])]),
    ("panji_semirang_04", "Raden Inu Kertapati sangat gembira setelah menemukan kembali kekasihnya di pendapa Gegelang.",
     [E("gembira", "EMOTION_STATE", [("Raden Inu Kertapati", "Agent")]),
      E("menemukan", "DISCOVERY", [("Raden Inu Kertapati", "Agent"), ("kekasihnya", "Theme"), ("pendapa Gegelang", "Location")])]),
    ("panji_semirang_04", "Prabu Lembu Amiluhur segera mengabarkan berita bahagia itu kepada Raja Daha melalui utusan berkuda.",
     [E("mengabarkan", "COMMUNICATION", [("Prabu Lembu Amiluhur", "Agent"), ("berita bahagia itu", "Theme"), ("Raja Daha", "Recipient"), ("utusan berkuda", "Instrument")])]),
    ("panji_semirang_04", "Akhirnya Raden Inu Kertapati menikah dengan Galuh Candrakirana dalam upacara agung di Kerajaan Kuripan.",
     [E("menikah", "MARRIAGE_RELATION", [("Raden Inu Kertapati", "Agent"), ("Galuh Candrakirana", "Patient"), ("Kerajaan Kuripan", "Location")])]),

    ("panji_asmarabangun_01", "Kerajaan Jenggala dan Kerajaan Kediri sejak lama menjalin persaudaraan erat di bawah pemerintahan Prabu Lembu Amiluhur dan Prabu Lembu Amijaya.",
     []),
    ("panji_asmarabangun_01", "Prabu Lembu Amijaya menjodohkan Dewi Sekartaji dengan Raden Panji Asmarabangun dari Jenggala.",
     [E("menjodohkan", "MARRIAGE_RELATION", [("Prabu Lembu Amijaya", "Agent"), ("Dewi Sekartaji", "Patient"), ("Raden Panji Asmarabangun", "Theme")])]),
    ("panji_asmarabangun_01", "Dari negeri Bantarangin, Prabu Klana Sewandana mengutus Patih Bujangganong untuk melamar Dewi Sekartaji di Kediri.",
     [E("mengutus", "COMMUNICATION", [("Bantarangin", "Source"), ("Prabu Klana Sewandana", "Agent"), ("Patih Bujangganong", "Recipient"), ("melamar Dewi Sekartaji", "Purpose")]),
      E("melamar", "MARRIAGE_RELATION", [("Patih Bujangganong", "Agent"), ("Dewi Sekartaji", "Patient"), ("Kediri", "Location")])]),
    ("panji_asmarabangun_01", "Patih Bujangganong menghadap Prabu Lembu Amijaya di pendapa Kediri untuk menyampaikan surat pinangan.",
     [E("menghadap", "MEETING", [("Patih Bujangganong", "Agent"), ("Prabu Lembu Amijaya", "Patient"), ("pendapa Kediri", "Location")]),
      E("menyampaikan", "COMMUNICATION", [("Patih Bujangganong", "Agent"), ("surat pinangan", "Theme"), ("Prabu Lembu Amijaya", "Recipient")])]),
    ("panji_asmarabangun_01", "Dewi Sekartaji berkata dengan tegas bahwa hatinya hanya terpaut kepada Raden Panji Asmarabangun.",
     [E("berkata", "COMMUNICATION", [("Dewi Sekartaji", "Agent")])]),

    ("panji_asmarabangun_02", "Mendengar lamarannya ditolak, Prabu Klana Sewandana menjadi sangat murka di istana Bantarangin.",
     [E("murka", "EMOTION_STATE", [("Prabu Klana Sewandana", "Agent"), ("istana Bantarangin", "Location")])]),
    ("panji_asmarabangun_02", "Prabu Klana Sewandana menitahkan seluruh prajurit Bantarangin untuk menyerbu Kerajaan Kediri pada esok pagi.",
     [E("menitahkan", "COMMAND_ORDER", [("Prabu Klana Sewandana", "Agent"), ("seluruh prajurit Bantarangin", "Recipient"), ("menyerbu Kerajaan Kediri", "Purpose")]),
      E("menyerbu", "CONFLICT", [("seluruh prajurit Bantarangin", "Agent"), ("Kerajaan Kediri", "Destination"), ("esok pagi", "Time")])]),
    ("panji_asmarabangun_02", "Pasukan Bantarangin mengepung gerbang selatan Kediri dengan membawa tombak dan panah.",
     [E("mengepung", "CONFLICT", [("Pasukan Bantarangin", "Agent"), ("gerbang selatan Kediri", "Location"), ("tombak dan panah", "Instrument")])]),
    ("panji_asmarabangun_02", "Demi keselamatan rakyat Kediri, Dewi Sekartaji diam-diam meninggalkan istana pada malam hari menuju pertapaan Dewi Kilisuci.",
     [E("meninggalkan", "MOVEMENT", [("Dewi Sekartaji", "Agent"), ("istana", "Source"), ("malam hari", "Time"), ("pertapaan Dewi Kilisuci", "Destination")])]),
    ("panji_asmarabangun_02", "Prabu Lembu Amijaya segera mengirim pesan darurat ke Jenggala agar Raden Panji datang membantu Kediri.",
     [E("mengirim pesan", "COMMUNICATION", [("Prabu Lembu Amijaya", "Agent"), ("Jenggala", "Destination")]),
      E("datang", "MOVEMENT", [("Raden Panji", "Agent"), ("Kediri", "Destination")])]),

    ("panji_asmarabangun_03", "Raden Panji Asmarabangun berangkat dari Jenggala menunggang kuda putih menuju Kediri bersama Patih Kuda Wanengpati.",
     [E("berangkat", "MOVEMENT", [("Raden Panji Asmarabangun", "Agent"), ("Jenggala", "Source"), ("kuda putih", "Instrument"), ("Kediri", "Destination")])]),
    ("panji_asmarabangun_03", "Di alun-alun Kediri, Raden Panji Asmarabangun bertarung sengit melawan Prabu Klana Sewandana menggunakan keris pusaka.",
     [E("bertarung", "CONFLICT", [("alun-alun Kediri", "Location"), ("Raden Panji Asmarabangun", "Agent"), ("Prabu Klana Sewandana", "Patient"), ("keris pusaka", "Instrument")])]),
    ("panji_asmarabangun_03", "Pasukan Jenggala berhasil menumpas barisan prajurit Bantarangin sebelum matahari terbenam.",
     [E("menumpas", "CONFLICT", [("Pasukan Jenggala", "Agent"), ("barisan prajurit Bantarangin", "Patient"), ("sebelum matahari terbenam", "Time")])]),
    ("panji_asmarabangun_03", "Setelah pertempuran usai, Raden Panji Asmarabangun segera mencari Dewi Sekartaji ke arah lereng Gunung Klothok.",
     [E("mencari", "SEARCH", [("Raden Panji Asmarabangun", "Agent"), ("Dewi Sekartaji", "Theme"), ("lereng Gunung Klothok", "Destination")])]),

    ("panji_asmarabangun_04", "Di Gua Selomangleng, Raden Panji Asmarabangun bertemu dengan Dewi Kilisuci yang sedang bertapa.",
     [E("bertemu", "MEETING", [("Gua Selomangleng", "Location"), ("Raden Panji Asmarabangun", "Agent"), ("Dewi Kilisuci", "Patient")])]),
    ("panji_asmarabangun_04", "Dewi Kilisuci memberi tahu Raden Panji Asmarabangun tempat persembunyian Dewi Sekartaji di padepokan hutan.",
     [E("memberi tahu", "COMMUNICATION", [("Dewi Kilisuci", "Agent"), ("Raden Panji Asmarabangun", "Recipient"), ("tempat persembunyian Dewi Sekartaji", "Theme"), ("padepokan hutan", "Location")])]),
    ("panji_asmarabangun_04", "Raden Panji Asmarabangun akhirnya menemukan Dewi Sekartaji dalam keadaan selamat di padepokan tersebut.",
     [E("menemukan", "DISCOVERY", [("Raden Panji Asmarabangun", "Agent"), ("Dewi Sekartaji", "Theme"), ("padepokan tersebut", "Location")])]),
    ("panji_asmarabangun_04", "Keduanya kembali ke Keraton Kediri dan bersanding di pelaminan dengan disaksikan rakyat Jenggala dan Kediri.",
     [E("kembali", "MOVEMENT", [("Keduanya", "Agent"), ("Keraton Kediri", "Destination")]),
      E("bersanding", "MARRIAGE_RELATION", [("Keduanya", "Agent")])]),

    ("panji_angreni_01", "Di Kerajaan Jenggala, Raden Panji Inu Kertapati menikah secara diam-diam dengan Dewi Angreni, putri Patih Jenggala.",
     [E("menikah", "MARRIAGE_RELATION", [("Kerajaan Jenggala", "Location"), ("Raden Panji Inu Kertapati", "Agent"), ("Dewi Angreni", "Patient")])]),
    ("panji_angreni_01", "Prabu Lembu Amiluhur merasa cemas karena Raden Panji enggan berangkat ke Kediri untuk menikahi Dewi Sekartaji.",
     [E("cemas", "EMOTION_STATE", [("Prabu Lembu Amiluhur", "Agent")]),
      E("berangkat", "MOVEMENT", [("Raden Panji", "Agent"), ("Kediri", "Destination"), ("menikahi Dewi Sekartaji", "Purpose")]),
      E("menikahi", "MARRIAGE_RELATION", [("Raden Panji", "Agent"), ("Dewi Sekartaji", "Patient")])]),
    ("panji_angreni_01", "Prabu Lembu Amiluhur memanggil Raden Brajanata dan Patih Jenggala ke ruang rahasia istana pada sore hari.",
     [E("memanggil", "COMMAND_ORDER", [("Prabu Lembu Amiluhur", "Agent"), ("Raden Brajanata", "Recipient"), ("ruang rahasia istana", "Location"), ("sore hari", "Time")])]),

    ("panji_angreni_02", "Untuk menjauhkan sang putra mahkota, Raja Jenggala menugaskan Raden Panji pergi berburu rusa ke hutan utara.",
     [E("menugaskan", "COMMAND_ORDER", [("Raja Jenggala", "Agent"), ("Raden Panji", "Recipient"), ("pergi berburu rusa ke hutan utara", "Purpose")]),
      E("pergi", "MOVEMENT", [("Raden Panji", "Agent"), ("hutan utara", "Destination")])]),
    ("panji_angreni_02", "Sementara Raden Panji berada di hutan, Raja Jenggala menitahkan prajurit khusus untuk menyingkirkan Dewi Angreni.",
     [E("menitahkan", "COMMAND_ORDER", [("Raja Jenggala", "Agent"), ("prajurit khusus", "Recipient"), ("menyingkirkan Dewi Angreni", "Purpose")])]),
    ("panji_angreni_02", "Dewi Angreni menghadapi nasib tragis dengan penuh keteguhan hati di taman belakang kepatihan.",
     []),
    ("panji_angreni_02", "Abdi setia Prasanta segera berlari menuju hutan utara untuk melaporkan kabar duka tersebut kepada Raden Panji.",
     [E("berlari", "MOVEMENT", [("Abdi setia Prasanta", "Agent"), ("hutan utara", "Destination"), ("melaporkan kabar duka tersebut kepada Raden Panji", "Purpose")]),
      E("melaporkan", "COMMUNICATION", [("Abdi setia Prasanta", "Agent"), ("kabar duka tersebut", "Theme"), ("Raden Panji", "Recipient")])]),

    ("panji_angreni_03", "Raden Panji segera kembali ke kepatihan Jenggala dengan memacu kudanya sekuat tenaga.",
     [E("kembali", "MOVEMENT", [("Raden Panji", "Agent"), ("kepatihan Jenggala", "Destination"), ("kudanya", "Instrument")])]),
    ("panji_angreni_03", "Melihat Dewi Angreni telah tiada, Raden Panji sangat sedih hingga jatuh sakit selama beberapa pekan.",
     [E("sedih", "EMOTION_STATE", [("Raden Panji", "Agent")]),
      E("jatuh sakit", "EMOTION_STATE", [("Raden Panji", "Agent"), ("selama beberapa pekan", "Time")])]),
    ("panji_angreni_03", "Dalam duka yang mendalam, Raden Panji memutuskan mengembara meninggalkan kemewahan Keraton Jenggala.",
     [E("mengembara", "MOVEMENT", [("Raden Panji", "Agent"), ("Keraton Jenggala", "Source")])]),

    ("panji_angreni_04", "Prabu Lembu Amiluhur menyesal atas keputusannya dan menyuruh Raden Brajanata menyusul Raden Panji.",
     [E("menyesal", "EMOTION_STATE", [("Prabu Lembu Amiluhur", "Agent")]),
      E("menyuruh", "COMMAND_ORDER", [("Prabu Lembu Amiluhur", "Agent"), ("Raden Brajanata", "Recipient"), ("menyusul Raden Panji", "Purpose")]),
      E("menyusul", "SEARCH", [("Raden Brajanata", "Agent"), ("Raden Panji", "Theme")])]),
    ("panji_angreni_04", "Di tepi Sungai Brantas, Raden Brajanata menemukan Raden Panji yang sedang merenung bersama Bancak dan Doyok.",
     [E("menemukan", "DISCOVERY", [("tepi Sungai Brantas", "Location"), ("Raden Brajanata", "Agent"), ("Raden Panji", "Theme")])]),
    ("panji_angreni_04", "Raden Brajanata membujuk adiknya agar pulang ke Jenggala demi menjaga kedamaian kerajaan.",
     [E("pulang", "MOVEMENT", [("adiknya", "Agent"), ("Jenggala", "Destination")])]),

    ("panji_jayakusuma_01", "Ketika Dewi Sekartaji menghilang secara misterius dari Daha, Raden Panji merasa sangat rindu dan gelisah.",
     [E("rindu", "EMOTION_STATE", [("Raden Panji", "Agent")])]),
    ("panji_jayakusuma_01", "Raden Panji berganti nama menjadi Panji Jayakusuma sebelum berangkat menuju Kerajaan Gegelang.",
     [E("berganti nama", "DISGUISE", [("Raden Panji", "Agent"), ("Panji Jayakusuma", "Theme")]),
      E("berangkat", "MOVEMENT", [("Raden Panji", "Agent"), ("Kerajaan Gegelang", "Destination")])]),
    ("panji_jayakusuma_01", "Abdi setia Punta dan Kertala ikut menemani Panji Jayakusuma menelusuri desa-desa di sepanjang jalur menuju Ngurawan.",
     [E("menelusuri", "SEARCH", [("Panji Jayakusuma", "Agent"), ("desa-desa", "Location"), ("Ngurawan", "Destination")])]),

    ("panji_jayakusuma_02", "Di alun-alun Ngurawan, Panji Jayakusuma bertanya kepada para pedagang keliling tentang kabar putri Daha.",
     [E("bertanya", "COMMUNICATION", [("alun-alun Ngurawan", "Location"), ("Panji Jayakusuma", "Agent"), ("para pedagang keliling", "Recipient"), ("kabar putri Daha", "Theme")])]),
    ("panji_jayakusuma_02", "Seorang pedagang tua memberi tahu Panji Jayakusuma bahwa pasukan musuh dari seberang telah menyerang perbatasan Gegelang.",
     [E("memberi tahu", "COMMUNICATION", [("Seorang pedagang tua", "Agent"), ("Panji Jayakusuma", "Recipient")]),
      E("menyerang", "CONFLICT", [("pasukan musuh dari seberang", "Agent"), ("perbatasan Gegelang", "Destination")])]),
    ("panji_jayakusuma_02", "Panji Jayakusuma segera menuju Keraton Gegelang untuk menghadap Raja Gegelang.",
     [E("menuju", "MOVEMENT", [("Panji Jayakusuma", "Agent"), ("Keraton Gegelang", "Destination"), ("menghadap Raja Gegelang", "Purpose")]),
      E("menghadap", "MEETING", [("Panji Jayakusuma", "Agent"), ("Raja Gegelang", "Patient")])]),

    ("panji_jayakusuma_03", "Raja Gegelang menugaskan Panji Jayakusuma memimpin barisan depan untuk melawan penyerbuan musuh.",
     [E("menugaskan", "COMMAND_ORDER", [("Raja Gegelang", "Agent"), ("Panji Jayakusuma", "Recipient"), ("melawan penyerbuan musuh", "Purpose")]),
      E("melawan", "CONFLICT", [("Panji Jayakusuma", "Agent"), ("penyerbuan musuh", "Patient")])]),
    ("panji_jayakusuma_03", "Dengan keris pusaka di tangannya, Panji Jayakusuma bertarung gagah berani di lembah perbatasan.",
     [E("bertarung", "CONFLICT", [("keris pusaka", "Instrument"), ("Panji Jayakusuma", "Agent"), ("lembah perbatasan", "Location")])]),

    ("panji_jayakusuma_04", "Setelah kemenangan besar itu, Raja Gegelang menyadari bahwa Panji Jayakusuma sebenarnya adalah putra mahkota Jenggala.",
     [E("menyadari", "DISCOVERY", [("Raja Gegelang", "Agent"), ("Panji Jayakusuma", "Theme")])]),
    ("panji_jayakusuma_04", "Di taman istana Gegelang, Panji Jayakusuma akhirnya berjumpa kembali dengan Dewi Sekartaji yang selama ini berlindung di sana.",
     [E("berjumpa", "MEETING", [("taman istana Gegelang", "Location"), ("Panji Jayakusuma", "Agent"), ("Dewi Sekartaji", "Patient")])]),

    ("panji_kuda_narawangsa_01", "Untuk menguji kesetiaan suaminya, Dewi Sekartaji meninggalkan taman sari Daha pada waktu fajar.",
     [E("meninggalkan", "MOVEMENT", [("Dewi Sekartaji", "Agent"), ("taman sari Daha", "Source"), ("waktu fajar", "Time")])]),
    ("panji_kuda_narawangsa_01", "Dewi Sekartaji menyamar sebagai pemuda tampan bernama Raden Kuda Narawangsa dengan mengenakan busana kesatria.",
     [E("menyamar", "DISGUISE", [("Dewi Sekartaji", "Agent"), ("Raden Kuda Narawangsa", "Theme"), ("busana kesatria", "Instrument")])]),
    ("panji_kuda_narawangsa_01", "Raden Kuda Narawangsa tiba di Kerajaan Jenggala dan menghadap Prabu Lembu Amiluhur di pendapa agung.",
     [E("tiba", "MOVEMENT", [("Raden Kuda Narawangsa", "Agent"), ("Kerajaan Jenggala", "Destination")]),
      E("menghadap", "MEETING", [("Raden Kuda Narawangsa", "Agent"), ("Prabu Lembu Amiluhur", "Patient"), ("pendapa agung", "Location")])]),

    ("panji_kuda_narawangsa_02", "Raden Panji Asmarabangun merasa sangat rindu kepada Dewi Sekartaji yang menghilang tanpa pesan.",
     [E("rindu", "EMOTION_STATE", [("Raden Panji Asmarabangun", "Agent"), ("Dewi Sekartaji", "Patient")])]),
    ("panji_kuda_narawangsa_02", "Raden Kuda Narawangsa diangkat menjadi abdi dekat istana dan sering berbincang bersama Raden Panji di taman.",
     []),
    ("panji_kuda_narawangsa_02", "Pada suatu malam, Raden Kuda Narawangsa menggelar pertunjukan wayang kulit yang mengisahkan kerinduan sepasang kekasih.",
     []),

    ("panji_kuda_narawangsa_03", "Raden Panji memerintahkan Bancak dan Doyok untuk menyelidiki asal-usul Raden Kuda Narawangsa secara diam-diam.",
     [E("memerintahkan", "COMMAND_ORDER", [("Raden Panji", "Agent"), ("Bancak dan Doyok", "Recipient"), ("menyelidiki asal-usul Raden Kuda Narawangsa", "Purpose")]),
      E("menyelidiki", "SEARCH", [("Bancak dan Doyok", "Agent"), ("asal-usul Raden Kuda Narawangsa", "Theme")])]),
    ("panji_kuda_narawangsa_03", "Bancak melaporkan kepada Raden Panji bahwa gerak-gerik Raden Kuda Narawangsa sangat mirip dengan Dewi Sekartaji.",
     [E("melaporkan", "COMMUNICATION", [("Bancak", "Agent"), ("Raden Panji", "Recipient")])]),

    ("panji_kuda_narawangsa_04", "Di balai taman Jenggala, Raden Panji akhirnya mengenali cincin pusaka di jari Raden Kuda Narawangsa.",
     [E("mengenali", "DISCOVERY", [("balai taman Jenggala", "Location"), ("Raden Panji", "Agent"), ("cincin pusaka", "Theme")])]),
    ("panji_kuda_narawangsa_04", "Dewi Sekartaji mengaku bahwa dirinya adalah Raden Kuda Narawangsa dan keduanya merasa sangat terharu.",
     [E("mengaku", "DISGUISE", [("Dewi Sekartaji", "Agent")]),
      E("terharu", "EMOTION_STATE", [("keduanya", "Agent")])]),

    ("ande_ande_lumut_01", "Dalam pengembaraannya mencari Dewi Sekartaji, Raden Panji Asmarabangun tiba di Desa Dadapan yang tenang.",
     [E("mencari", "SEARCH", [("Raden Panji Asmarabangun", "Agent"), ("Dewi Sekartaji", "Theme")]),
      E("tiba", "MOVEMENT", [("Raden Panji Asmarabangun", "Agent"), ("Desa Dadapan", "Destination")])]),
    ("ande_ande_lumut_01", "Di Desa Dadapan, Raden Panji menyamar sebagai pemuda desa bernama Ande-Ande Lumut dan tinggal di rumah Mbok Randa Dadapan.",
     [E("menyamar", "DISGUISE", [("Desa Dadapan", "Location"), ("Raden Panji", "Agent"), ("Ande-Ande Lumut", "Theme")])]),
    ("ande_ande_lumut_01", "Sementara itu, Dewi Sekartaji menyamar sebagai gadis sederhana bernama Klenting Kuning di sebuah desa seberang sungai.",
     [E("menyamar", "DISGUISE", [("Dewi Sekartaji", "Agent"), ("Klenting Kuning", "Theme"), ("desa seberang sungai", "Location")])]),
    ("ande_ande_lumut_01", "Ande-Ande Lumut menyuruh Mbok Randa Dadapan mengumumkan sayembara pencarian calon istri ke desa-desa sekitar.",
     [E("menyuruh", "COMMAND_ORDER", [("Ande-Ande Lumut", "Agent"), ("Mbok Randa Dadapan", "Recipient"), ("mengumumkan sayembara pencarian calon istri", "Purpose")])]),

    ("ande_ande_lumut_02", "Klenting Abang, Klenting Ijo, dan Klenting Biru segera berangkat menuju Desa Dadapan pada pagi hari.",
     [E("berangkat", "MOVEMENT", [("Klenting Abang", "Agent"), ("Desa Dadapan", "Destination"), ("pagi hari", "Time")])]),
    ("ande_ande_lumut_02", "Klenting Kuning menyusul kakak-kakak tirinya dengan membawa pusaka berupa cambuk lidi pemberian bangau sakti.",
     [E("menyusul", "SEARCH", [("Klenting Kuning", "Agent"), ("kakak-kakak tirinya", "Theme"), ("cambuk lidi", "Instrument")])]),
    ("ande_ande_lumut_02", "Di tepi sungai yang lebar, para gadis itu bertemu dengan Yuyu Kangkang yang menjaga penyeberangan.",
     [E("bertemu", "MEETING", [("tepi sungai yang lebar", "Location"), ("para gadis itu", "Agent"), ("Yuyu Kangkang", "Patient")])]),
    ("ande_ande_lumut_02", "Yuyu Kangkang menghalangi langkah Klenting Kuning di tepi sungai karena ia menolak memberi imbalan ciuman.",
     [E("menghalangi", "CONFLICT", [("Yuyu Kangkang", "Agent"), ("Klenting Kuning", "Patient"), ("tepi sungai", "Location")])]),
    ("ande_ande_lumut_02", "Klenting Kuning memukul air sungai dengan cambuk lidi sehingga sungai itu menyurut dan ia dapat menyeberang dengan selamat.",
     [E("menyeberang", "MOVEMENT", [("Klenting Kuning", "Agent"), ("cambuk lidi", "Instrument")])]),

    ("ande_ande_lumut_03", "Setibanya di rumah Mbok Randa Dadapan, Klenting Abang dan saudara-saudaranya melamar Ande-Ande Lumut.",
     [E("melamar", "MARRIAGE_RELATION", [("rumah Mbok Randa Dadapan", "Location"), ("Klenting Abang", "Agent"), ("Ande-Ande Lumut", "Patient")])]),
    ("ande_ande_lumut_03", "Ande-Ande Lumut berkata kepada Mbok Randa Dadapan bahwa ia menolak semua gadis yang telah dicium Yuyu Kangkang.",
     [E("berkata", "COMMUNICATION", [("Ande-Ande Lumut", "Agent"), ("Mbok Randa Dadapan", "Recipient")])]),
    ("ande_ande_lumut_03", "Tidak lama kemudian, Klenting Kuning datang ke halaman rumah Mbok Randa Dadapan dengan pakaian lusuh.",
     [E("datang", "MOVEMENT", [("Klenting Kuning", "Agent"), ("halaman rumah Mbok Randa Dadapan", "Destination")])]),

    ("ande_ande_lumut_04", "Ande-Ande Lumut segera mengenali Klenting Kuning sebagai Dewi Sekartaji yang selama ini dicarinya.",
     [E("mengenali", "DISCOVERY", [("Ande-Ande Lumut", "Agent"), ("Klenting Kuning", "Theme")])]),
    ("ande_ande_lumut_04", "Ande-Ande Lumut memilih Klenting Kuning sebagai istrinya dan mereka kembali bersama ke Keraton Jenggala.",
     [E("kembali", "MOVEMENT", [("mereka", "Agent"), ("Keraton Jenggala", "Destination")])]),

    ("keong_mas_01", "Dewi Galuh Ajeng merasa sangat iri dan marah melihat pertunangan Dewi Candrakirana dengan Raden Inu Kertapati.",
     [E("marah", "EMOTION_STATE", [("Dewi Galuh Ajeng", "Agent")])]),
    ("keong_mas_01", "Pada malam kelam, Dewi Galuh Ajeng pergi menemui seorang nenek sihir di pinggir hutan Daha.",
     [E("pergi", "MOVEMENT", [("malam kelam", "Time"), ("Dewi Galuh Ajeng", "Agent"), ("pinggir hutan Daha", "Destination")])]),
    ("keong_mas_01", "Dewi Galuh Ajeng menyuruh nenek sihir itu mengutuk Dewi Candrakirana agar tersingkir dari istana.",
     [E("menyuruh", "COMMAND_ORDER", [("Dewi Galuh Ajeng", "Agent"), ("nenek sihir itu", "Recipient"), ("mengutuk Dewi Candrakirana", "Purpose")]),
      E("mengutuk", "CONFLICT", [("nenek sihir itu", "Agent"), ("Dewi Candrakirana", "Patient")])]),
    ("keong_mas_01", "Akibat mantra jahat nenek sihir, Dewi Candrakirana mengubah wujud menjadi keong mas dan hanyut ke sungai.",
     [E("mengubah wujud", "DISGUISE", [("Dewi Candrakirana", "Agent"), ("keong mas", "Theme")])]),

    ("keong_mas_02", "Keesokan paginya, Mbok Randa dari Desa Dadapan menemukan keong mas berkilauan di jala ikannya.",
     [E("menemukan", "DISCOVERY", [("Keesokan paginya", "Time"), ("Mbok Randa", "Agent"), ("keong mas", "Theme"), ("jala ikannya", "Instrument")])]),
    ("keong_mas_02", "Mbok Randa pulang ke gubuknya dengan membawa keong mas itu lalu meletakkannya di dalam tempayan.",
     [E("pulang", "MOVEMENT", [("Mbok Randa", "Agent"), ("gubuknya", "Destination"), ("keong mas itu", "Theme")])]),
    ("keong_mas_02", "Suatu siang, Mbok Randa terkejut saat mengetahui bahwa keong mas itu sebenarnya adalah Putri Daha.",
     [E("mengetahui", "DISCOVERY", [("Suatu siang", "Time"), ("Mbok Randa", "Agent"), ("Putri Daha", "Theme")])]),

    ("keong_mas_03", "Di Keraton Kuripan, Raden Inu Kertapati sangat sedih mendengar berita hilangnya Dewi Candrakirana.",
     [E("sedih", "EMOTION_STATE", [("Keraton Kuripan", "Location"), ("Raden Inu Kertapati", "Agent")])]),
    ("keong_mas_03", "Raden Inu Kertapati berangkat dari Kuripan dengan menyamar sebagai rakyat biasa untuk mencari Dewi Candrakirana.",
     [E("berangkat", "MOVEMENT", [("Raden Inu Kertapati", "Agent"), ("Kuripan", "Source"), ("mencari Dewi Candrakirana", "Purpose")]),
      E("menyamar", "DISGUISE", [("Raden Inu Kertapati", "Agent"), ("rakyat biasa", "Theme")]),
      E("mencari", "SEARCH", [("Raden Inu Kertapati", "Agent"), ("Dewi Candrakirana", "Theme")])]),
    ("keong_mas_03", "Seorang kakek sakti memberi tahu Raden Inu Kertapati agar berjalan menuju Desa Dadapan.",
     [E("memberi tahu", "COMMUNICATION", [("Seorang kakek sakti", "Agent"), ("Raden Inu Kertapati", "Recipient")]),
      E("berjalan", "MOVEMENT", [("Raden Inu Kertapati", "Agent"), ("Desa Dadapan", "Destination")])]),

    ("keong_mas_04", "Di gubuk Mbok Randa, Raden Inu Kertapati menemukan Dewi Candrakirana yang sedang memasak di dapur.",
     [E("menemukan", "DISCOVERY", [("gubuk Mbok Randa", "Location"), ("Raden Inu Kertapati", "Agent"), ("Dewi Candrakirana", "Theme")])]),
    ("keong_mas_04", "Setelah kutukan lenyap, Raden Inu Kertapati dan Dewi Candrakirana kembali ke Daha untuk membongkar kejahatan Dewi Galuh Ajeng.",
     [E("kembali", "MOVEMENT", [("Raden Inu Kertapati", "Agent"), ("Daha", "Destination")])]),

    ("cekel_wanengpati_01", "Raden Panji menyamar sebagai pengembara bernama Cekel Wanengpati ketika memasuki wilayah Kerajaan Daha.",
     [E("menyamar", "DISGUISE", [("Raden Panji", "Agent"), ("Cekel Wanengpati", "Theme")]),
      E("memasuki", "MOVEMENT", [("Raden Panji", "Agent"), ("Kerajaan Daha", "Destination")])]),
    ("cekel_wanengpati_01", "Cekel Wanengpati menghadap Raja Daha bersama dua abdi setianya untuk menawarkan pengabdian.",
     [E("menghadap", "MEETING", [("Cekel Wanengpati", "Agent"), ("Raja Daha", "Patient"), ("menawarkan pengabdian", "Purpose")])]),
    ("cekel_wanengpati_02", "Pada musim kemarau itu, Raja Lasem mengirim pesan ancaman kepada Raja Daha agar menyerahkan putrinya.",
     [E("mengirim pesan", "COMMUNICATION", [("musim kemarau itu", "Time"), ("Raja Lasem", "Agent"), ("Raja Daha", "Recipient")])]),
    ("cekel_wanengpati_02", "Pasukan Raja Lasem menyerang pos penjagaan Daha pada dini hari dengan menggunakan panah api.",
     [E("menyerang", "CONFLICT", [("Pasukan Raja Lasem", "Agent"), ("pos penjagaan Daha", "Location"), ("dini hari", "Time"), ("panah api", "Instrument")])]),
    ("cekel_wanengpati_03", "Raja Daha memerintahkan Cekel Wanengpati memimpin pasukan untuk menggempur perkemahan Raja Lasem.",
     [E("memerintahkan", "COMMAND_ORDER", [("Raja Daha", "Agent"), ("Cekel Wanengpati", "Recipient"), ("menggempur perkemahan Raja Lasem", "Purpose")]),
      E("menggempur", "CONFLICT", [("Cekel Wanengpati", "Agent"), ("perkemahan Raja Lasem", "Destination")])]),
    ("cekel_wanengpati_03", "Cekel Wanengpati menghunus keris pusaka dan bertarung melawan panglima perang Lasem di padang rumput.",
     [E("menghunus", "CONFLICT", [("Cekel Wanengpati", "Agent"), ("keris pusaka", "Instrument")]),
      E("bertarung", "CONFLICT", [("Cekel Wanengpati", "Agent"), ("panglima perang Lasem", "Patient"), ("padang rumput", "Location")])]),
    ("cekel_wanengpati_04", "Setelah pasukan Lasem dikalahkan, terbongkar identitas Cekel Wanengpati sebagai Raden Inu Kertapati dari Jenggala.",
     [E("terbongkar", "DISCOVERY", [("identitas Cekel Wanengpati", "Theme")])]),

    ("panji_laras_01", "Di Keraton Jenggala, selir istana yang licik memfitnah Permaisuri Jenggala dengan bantuan tabib palsu.",
     [E("memfitnah", "CONFLICT", [("Keraton Jenggala", "Location"), ("selir istana", "Agent"), ("Permaisuri Jenggala", "Patient"), ("tabib palsu", "Instrument")])]),
    ("panji_laras_01", "Raden Putra sangat murka lalu menitahkan Patih Jenggala untuk membuang sang permaisuri ke hutan belantara.",
     [E("murka", "EMOTION_STATE", [("Raden Putra", "Agent")]),
      E("menitahkan", "COMMAND_ORDER", [("Raden Putra", "Agent"), ("Patih Jenggala", "Recipient"), ("membuang sang permaisuri ke hutan belantara", "Purpose")])]),
    ("panji_laras_02", "Di tengah hutan belantara, Panji Laras tumbuh menjadi anak yang cerdas bersama ayam jago saktinya.",
     []),
    ("panji_laras_02", "Suatu pagi, Panji Laras berangkat dari hutan menuju ibu kota Jenggala dengan membawa ayam jago saktinya.",
     [E("berangkat", "MOVEMENT", [("Suatu pagi", "Time"), ("Panji Laras", "Agent"), ("hutan", "Source"), ("ibu kota Jenggala", "Destination"), ("ayam jago saktinya", "Theme")])]),
    ("panji_laras_03", "Di alun-alun Jenggala, Panji Laras menghadap Raden Putra untuk mengikuti adu ayam kerajaan.",
     [E("menghadap", "MEETING", [("alun-alun Jenggala", "Location"), ("Panji Laras", "Agent"), ("Raden Putra", "Patient")])]),
    ("panji_laras_03", "Ayam jago milik Panji Laras berkokok lantang dan mengabarkan bahwa Panji Laras adalah putra kandung Raden Putra.",
     [E("mengabarkan", "COMMUNICATION", [("Ayam jago milik Panji Laras", "Agent")])]),
    ("panji_laras_04", "Raden Putra menyadari kesalahan besarnya dan segera mencari Permaisuri Jenggala ke dalam hutan.",
     [E("menyadari", "DISCOVERY", [("Raden Putra", "Agent"), ("kesalahan besarnya", "Theme")]),
      E("mencari", "SEARCH", [("Raden Putra", "Agent"), ("Permaisuri Jenggala", "Theme"), ("dalam hutan", "Destination")])]),
    ("panji_laras_04", "Setelah menemukan sang permaisuri, Raden Putra membawa istri dan Panji Laras kembali ke Keraton Jenggala.",
     [E("menemukan", "DISCOVERY", [("Raden Putra", "Agent"), ("sang permaisuri", "Theme")]),
      E("kembali", "MOVEMENT", [("Raden Putra", "Agent"), ("Keraton Jenggala", "Destination")])]),

    ("panji_wulung_01", "Di Kerajaan Sokadana, seorang selir memfitnah Raden Panji Wulung di hadapan Prabu Dewakeswari.",
     [E("memfitnah", "CONFLICT", [("Kerajaan Sokadana", "Location"), ("seorang selir", "Agent"), ("Raden Panji Wulung", "Patient")])]),
    ("panji_wulung_01", "Prabu Dewakeswari merasa murka dan memerintahkan pengawal untuk mengusir Raden Panji Wulung dari istana.",
     [E("murka", "EMOTION_STATE", [("Prabu Dewakeswari", "Agent")]),
      E("memerintahkan", "COMMAND_ORDER", [("Prabu Dewakeswari", "Agent"), ("pengawal", "Recipient"), ("mengusir Raden Panji Wulung dari istana", "Purpose")])]),
    ("panji_wulung_02", "Raden Panji Wulung meninggalkan Sokadana bersama dua abdi setianya, Janggala dan Janggali, menuju arah timur.",
     [E("meninggalkan", "MOVEMENT", [("Raden Panji Wulung", "Agent"), ("Sokadana", "Source"), ("arah timur", "Destination")])]),
    ("panji_wulung_02", "Di hutan perbatasan, Raden Panji Wulung menyelamatkan dan bertemu dengan Putri Andayaningrat dari Kerajaan Cempa.",
     [E("bertemu", "MEETING", [("hutan perbatasan", "Location"), ("Raden Panji Wulung", "Agent"), ("Putri Andayaningrat", "Patient")])]),
    ("panji_wulung_03", "Raden Panji Wulung melawan gerombolan pemberontak yang mengepung rombongan Putri Andayaningrat dengan keris pusakanya.",
     [E("melawan", "CONFLICT", [("Raden Panji Wulung", "Agent"), ("gerombolan pemberontak", "Patient"), ("keris pusakanya", "Instrument")]),
      E("mengepung", "CONFLICT", [("gerombolan pemberontak", "Agent"), ("rombongan Putri Andayaningrat", "Patient")])]),
    ("panji_wulung_03", "Raja Cempa menyambut kedatangan Raden Panji Wulung dengan penuh penghormatan di balairung istana Cempa.",
     [E("menyambut", "MEETING", [("Raja Cempa", "Agent"), ("Raden Panji Wulung", "Patient"), ("balairung istana Cempa", "Location")])]),
    ("panji_wulung_04", "Setelah fitnah di Sokadana terbongkar, Raden Panji Wulung menikah dengan Putri Andayaningrat di Kerajaan Cempa.",
     [E("terbongkar", "DISCOVERY", [("Sokadana", "Location"), ("fitnah", "Theme")]),
      E("menikah", "MARRIAGE_RELATION", [("Raden Panji Wulung", "Agent"), ("Putri Andayaningrat", "Patient"), ("Kerajaan Cempa", "Location")])]),
]


# ============================================================================
# 2. ONTOLOGI LORE KETAT PER LAKON
# ============================================================================

LAKON_LORE: Dict[str, Dict[str, Any]] = {
    "panji_semirang": {
        "kingdom": "Kerajaan Kuripan",
        "kingdoms": ["Kerajaan Kuripan", "Kerajaan Daha", "Kerajaan Gegelang"],
        "heroes": ["Raden Inu Kertapati", "Raden Panji", "Putra Mahkota Kuripan"],
        "heroines": ["Galuh Candrakirana", "Dewi Sekartaji", "Putri Daha"],
        "warriors": ["Raden Inu Kertapati", "Panji Jayeng Kesuma", "Panji Semirang", "Raden Brajanata", "Patih Kuripan", "prajurit Gegelang"],
        "kings": ["Prabu Lembu Amiluhur", "Raja Daha", "Raja Gegelang"],
        "allies": ["Raden Brajanata", "Patih Kuripan", "pengawal Kuripan", "abdi setia Prasanta", "utusan Daha"],
        "military_enemies": ["Raja Mataun", "pasukan Raja Mataun", "laskar penyerbu dari seberang"],
        "intriguers": ["Paduka Liku", "Galuh Ajeng", "mata-mata Paduka Liku"],
        "disguise_pairs": [
            ("Galuh Candrakirana", "Panji Semirang"),
            ("Dewi Sekartaji", "kesatria muda Asmarantaka"),
            ("Raden Inu Kertapati", "Panji Jayeng Kesuma"),
            ("Raden Panji", "pengembara dari Kuripan"),
        ],
        "routes": [
            ("Keraton Kuripan", "Kerajaan Daha"),
            ("Kerajaan Daha", "negeri Asmarantaka"),
            ("Kerajaan Daha", "Kerajaan Gegelang"),
            ("negeri Asmarantaka", "Kerajaan Gegelang"),
            ("Kerajaan Gegelang", "Keraton Kuripan"),
            ("Keraton Kuripan", "Kerajaan Gegelang"),
        ],
        "palace_halls": ["balairung Daha", "pendapa Gegelang", "Keraton Kuripan", "keputren Daha", "pendapa Kuripan"],
        "nature_spots": ["hutan perbatasan Daha", "perbatasan Asmarantaka", "lembah timur Gegelang", "pesisir utara"],
        "locations": ["balairung Daha", "pendapa Gegelang", "keputren Daha", "hutan perbatasan Daha", "perkemahan Asmarantaka", "taman sari Kuripan"],
        "vehicles": ["kuda perang", "kuda pilihan", "kereta kerajaan", "perahu layar"],
        "weapons": ["keris pusaka", "pedang baja", "tombak perang", "panah api"],
        "physical_items": ["surat pinangan", "cincin pertunangan", "harta persembahan", "selendang sutra", "surat bersegel kerajaan"],
        "info_topics": ["kabar hilangnya Galuh Candrakirana", "pesan rahasia dari Kuripan", "rencana pernikahan agung", "laporan perbatasan Asmarantaka"],
        "couples": [("Raden Inu Kertapati", "Galuh Candrakirana"), ("Raden Panji", "Dewi Sekartaji")],
        "marriage_venues": ["Keraton Kuripan", "Keraton Daha", "pendapa Gegelang"],
    },
    "panji_asmarabangun": {
        "kingdom": "Kerajaan Kediri",
        "kingdoms": ["Kerajaan Jenggala", "Kerajaan Kediri"],
        "heroes": ["Raden Panji Asmarabangun", "Raden Panji", "Putra Mahkota Jenggala"],
        "heroines": ["Dewi Sekartaji", "Galuh Candrakirana", "Putri Kediri"],
        "warriors": ["Raden Panji Asmarabangun", "Patih Kuda Wanengpati", "Raden Brajanata", "prajurit Jenggala", "pengawal Kediri"],
        "kings": ["Prabu Lembu Amiluhur", "Prabu Lembu Amijaya", "Raja Kediri"],
        "allies": ["Patih Kuda Wanengpati", "Raden Brajanata", "Dewi Kilisuci", "Dewi Ragil Kuning", "pengawal Kediri", "prajurit Jenggala"],
        "military_enemies": ["Prabu Klana Sewandana", "Patih Bujangganong", "pasukan Bantarangin", "laskar Bantarangin"],
        "intriguers": ["Patih Bujangganong", "mata-mata Bantarangin"],
        "disguise_pairs": [
            ("Raden Panji Asmarabangun", "Panji Kelana"),
            ("Raden Panji", "kesatria pengelana"),
            ("Dewi Sekartaji", "pertapa wanita di gunung"),
            ("Galuh Candrakirana", "pelayan padepokan"),
        ],
        "routes": [
            ("Keraton Jenggala", "Kerajaan Kediri"),
            ("Kerajaan Kediri", "Gua Selomangleng"),
            ("negeri Bantarangin", "Kerajaan Kediri"),
            ("Kerajaan Kediri", "padepokan Gunung Wilis"),
            ("Gua Selomangleng", "Keraton Kediri"),
            ("Keraton Kediri", "Keraton Jenggala"),
        ],
        "palace_halls": ["pendapa Kediri", "balairung Jenggala", "Keraton Kediri", "Keraton Jenggala"],
        "nature_spots": ["Gua Selomangleng", "lereng Gunung Klothok", "tepi Sungai Brantas", "padepokan Gunung Wilis"],
        "locations": ["pendapa Kediri", "balairung Jenggala", "Gua Selomangleng", "alun-alun Kediri", "tepi Sungai Brantas", "gerbang selatan Kediri"],
        "vehicles": ["kuda putih", "kuda perang", "kereta kencana"],
        "weapons": ["keris pusaka", "tombak kerajaan", "panah api", "pedang pusaka"],
        "physical_items": ["surat lamaran", "keris pusaka", "panji kerajaan", "cincin emas", "surat darurat"],
        "info_topics": ["kabar penyerbuan Bantarangin", "kabar keberadaan Dewi Sekartaji", "titah raja Kediri", "laporan pertempuran"],
        "couples": [("Raden Panji Asmarabangun", "Dewi Sekartaji"), ("Raden Panji", "Galuh Candrakirana")],
        "marriage_venues": ["Keraton Kediri", "Keraton Jenggala", "balairung Kediri"],
    },
    "panji_angreni": {
        "kingdom": "Kerajaan Jenggala",
        "kingdoms": ["Kerajaan Jenggala", "Kerajaan Kediri"],
        "heroes": ["Raden Panji Inu Kertapati", "Raden Panji", "Sang Pangeran Jenggala"],
        "heroines": ["Dewi Angreni", "Dewi Sekartaji"],
        "warriors": ["Raden Panji Inu Kertapati", "Raden Brajanata", "Patih Jenggala", "prajurit Jenggala"],
        "kings": ["Prabu Lembu Amiluhur", "Raja Jenggala"],
        "allies": ["Patih Jenggala", "Raden Brajanata", "Prasanta", "Bancak", "Doyok", "pengawal Jenggala"],
        "military_enemies": ["prajurit utusan rahasia", "pasukan penyerang bayaran"],
        "intriguers": ["penasihat licik istana", "utusan rahasia istana"],
        "disguise_pairs": [
            ("Raden Panji Inu Kertapati", "pengembara berduka"),
            ("Raden Panji", "satria kelana tanpa gelar"),
        ],
        "routes": [
            ("Keraton Jenggala", "hutan perburuan utara"),
            ("hutan perburuan utara", "kepatihan Jenggala"),
            ("Keraton Jenggala", "tepi Sungai Brantas"),
            ("tepi Sungai Brantas", "Keraton Jenggala"),
            ("Keraton Jenggala", "Kerajaan Kediri"),
        ],
        "palace_halls": ["pendapa kepatihan Jenggala", "balairung Jenggala", "ruang rahasia keraton", "Keraton Jenggala"],
        "nature_spots": ["hutan perburuan utara", "tepi Sungai Brantas", "taman belakang kepatihan", "padepokan gunung"],
        "locations": ["kepatihan Jenggala", "taman sari istana", "hutan perburuan utara", "tepi Sungai Brantas", "balairung Jenggala"],
        "vehicles": ["kuda pacu", "kuda kerajaan", "kereta kuda"],
        "weapons": ["keris pusaka", "busur panah", "tombak panjang"],
        "physical_items": ["selendang Dewi Angreni", "surat titah raja", "pusaka kenangan", "cincin emas"],
        "info_topics": ["kabar duka dari kepatihan", "perintah rahasia raja", "kabar kepergian Raden Panji", "rencana perjodohan ke Kediri"],
        "couples": [("Raden Panji Inu Kertapati", "Dewi Angreni"), ("Raden Panji", "Dewi Sekartaji")],
        "marriage_venues": ["kepatihan Jenggala", "Keraton Jenggala", "Keraton Kediri"],
    },
    "panji_jayakusuma": {
        "kingdom": "Kerajaan Gegelang",
        "kingdoms": ["Kerajaan Gegelang", "Kerajaan Ngurawan", "Kerajaan Jenggala"],
        "heroes": ["Raden Panji", "Raden Inu Kertapati", "Putra Mahkota Jenggala"],
        "heroines": ["Dewi Sekartaji", "Galuh Candrakirana"],
        "warriors": ["Panji Jayakusuma", "Raden Panji", "Raden Brajanata", "prajurit Gegelang", "pengawal Ngurawan"],
        "kings": ["Raja Gegelang", "Prabu Lembu Amiseno", "Prabu Lembu Amisani", "Prabu Lembu Amiluhur"],
        "allies": ["Punta", "Kertala", "Prasanta", "prajurit Gegelang", "pengawal Ngurawan", "Raden Brajanata"],
        "military_enemies": ["Raja Lasem", "pasukan musuh dari seberang", "bajak laut pesisir", "gerombolan penyamun"],
        "intriguers": ["mata-mata Raja Lasem", "utusan musuh"],
        "disguise_pairs": [
            ("Raden Panji", "Panji Jayakusuma"),
            ("Raden Inu Kertapati", "dalang keliling"),
            ("Dewi Sekartaji", "dayang istana Gegelang"),
            ("Galuh Candrakirana", "perangkai bunga keraton"),
        ],
        "routes": [
            ("Keraton Jenggala", "Kerajaan Gegelang"),
            ("Kerajaan Gegelang", "Kerajaan Ngurawan"),
            ("Kerajaan Daha", "Kerajaan Gegelang"),
            ("Kerajaan Ngurawan", "Keraton Daha"),
            ("lembah perbatasan", "Keraton Gegelang"),
        ],
        "palace_halls": ["pendapa Gegelang", "balairung Ngurawan", "Keraton Gegelang", "taman istana Gegelang"],
        "nature_spots": ["lembah perbatasan", "desa pesisir timur", "hutan jati Ngurawan", "lereng bukit Gegelang"],
        "locations": ["alun-alun Ngurawan", "pendapa Gegelang", "pasar desa Ngurawan", "taman istana Gegelang", "lembah perbatasan"],
        "vehicles": ["kuda tunggangan", "kuda perang", "perahu dagang"],
        "weapons": ["keris pusaka", "tombak panjang", "pedang baja", "panah perang"],
        "physical_items": ["surat dari Jenggala", "kalung emas", "peta perjalanan", "keris pusaka"],
        "info_topics": ["kabar putri Daha", "berita serangan musuh", "laporan keamanan perbatasan", "asal-usul Panji Jayakusuma"],
        "couples": [("Raden Panji", "Dewi Sekartaji"), ("Raden Inu Kertapati", "Galuh Candrakirana")],
        "marriage_venues": ["pendapa Gegelang", "Keraton Jenggala", "Keraton Daha"],
    },
    "panji_kuda_narawangsa": {
        "kingdom": "Kerajaan Jenggala",
        "kingdoms": ["Kerajaan Jenggala", "Kerajaan Daha"],
        "heroes": ["Raden Panji Asmarabangun", "Raden Panji", "Sang Pangeran Jenggala"],
        "heroines": ["Dewi Sekartaji", "Galuh Candrakirana"],
        "warriors": ["Raden Panji Asmarabangun", "Patih Jenggala", "prajurit Jenggala", "pengawal istana"],
        "kings": ["Prabu Lembu Amiluhur", "Prabu Lembu Amijaya"],
        "allies": ["Bancak", "Doyok", "Dewi Ragil Kuning", "Patih Jenggala", "pengawal istana"],
        "military_enemies": ["prajurit pemberontak", "gerombolan pengacau batas negeri"],
        "intriguers": ["mata-mata asing", "dayang yang dengki"],
        "disguise_pairs": [
            ("Dewi Sekartaji", "Raden Kuda Narawangsa"),
            ("Galuh Candrakirana", "dalang muda istana"),
            ("Dewi Sekartaji", "abdi kesatria dari Daha"),
        ],
        "routes": [
            ("Kerajaan Daha", "Keraton Jenggala"),
            ("taman sari Daha", "Kerajaan Jenggala"),
            ("Keraton Jenggala", "Kerajaan Kediri"),
            ("balai wayang Jenggala", "pendapa agung Jenggala"),
        ],
        "palace_halls": ["pendapa agung Jenggala", "balai taman Jenggala", "keputren Jenggala", "bangsal pertunjukan"],
        "nature_spots": ["taman sari Daha", "pinggiran kota Jenggala", "tepi sungai dekat istana"],
        "locations": ["balai taman Jenggala", "pendapa agung Jenggala", "keputren Jenggala", "taman sari Daha", "bangsal pertunjukan"],
        "vehicles": ["kuda pilihan", "kereta kerajaan", "kuda tunggangan"],
        "weapons": ["keris pusaka", "tombak penjaga", "pedang kerajaan"],
        "physical_items": ["cincin pusaka", "surat dari Daha", "gulungan syair sindiran", "selendang sutra"],
        "info_topics": ["identitas Raden Kuda Narawangsa", "kabar dari Keraton Daha", "hasil penyelidikan di taman", "kabar kerinduan Raden Panji"],
        "couples": [("Raden Panji Asmarabangun", "Dewi Sekartaji"), ("Raden Panji", "Galuh Candrakirana")],
        "marriage_venues": ["Keraton Jenggala", "pendapa agung Jenggala"],
    },
    "ande_ande_lumut": {
        "kingdom": "Kerajaan Jenggala",
        "kingdoms": ["Kerajaan Jenggala"],
        "heroes": ["Raden Panji Asmarabangun", "Raden Panji"],
        "heroines": ["Dewi Sekartaji", "Galuh Candrakirana"],
        "warriors": ["Raden Panji Asmarabangun", "pengawal Jenggala", "prajurit Jenggala"],
        "kings": ["Prabu Lembu Amiluhur", "Raja Jenggala"],
        "allies": ["Mbok Randa Dadapan", "pengawal Jenggala", "tetua Desa Dadapan", "utusan Jenggala"],
        "military_enemies": ["gerombolan perampok sungai", "penyamun tepi hutan"],
        "intriguers": ["Klenting Abang", "Klenting Ijo", "Klenting Biru", "Yuyu Kangkang"],
        "disguise_pairs": [
            ("Raden Panji Asmarabangun", "Ande-Ande Lumut"),
            ("Raden Panji", "pemuda Desa Dadapan"),
            ("Dewi Sekartaji", "Klenting Kuning"),
            ("Galuh Candrakirana", "gadis desa berbusana lusuh"),
        ],
        "routes": [
            ("Keraton Jenggala", "Desa Dadapan"),
            ("desa seberang sungai", "Desa Dadapan"),
            ("Desa Dadapan", "Keraton Jenggala"),
            ("tepi sungai lebar", "rumah Mbok Randa Dadapan"),
        ],
        "palace_halls": ["balairung Jenggala", "pendapa Jenggala", "Keraton Jenggala"],
        "nature_spots": ["Desa Dadapan", "tepi sungai yang deras", "jalan setapak desa", "desa seberang sungai"],
        "locations": ["Desa Dadapan", "halaman rumah Mbok Randa Dadapan", "tepi sungai yang deras", "balai Desa Dadapan", "pendapa Jenggala"],
        "vehicles": ["perahu kecil", "kuda kerajaan", "kereta kencana"],
        "weapons": ["cambuk lidi sakti", "keris pusaka", "tombak pengawal"],
        "physical_items": ["cambuk lidi sakti", "cincin kerajaan", "surat undangan sayembara", "kain tenun halus"],
        "info_topics": ["kabar sayembara calon istri", "berita tentang Ande-Ande Lumut", "kabar keberadaan Klenting Kuning", "ulasan warga Desa Dadapan"],
        "couples": [("Ande-Ande Lumut", "Klenting Kuning"), ("Raden Panji Asmarabangun", "Dewi Sekartaji")],
        "marriage_venues": ["Keraton Jenggala", "Desa Dadapan"],
    },
    "keong_mas": {
        "kingdom": "Kerajaan Daha",
        "kingdoms": ["Kerajaan Daha", "Kerajaan Kuripan"],
        "heroes": ["Raden Inu Kertapati", "Raden Panji", "Pangeran Kuripan"],
        "heroines": ["Dewi Candrakirana", "Dewi Sekartaji", "Putri Daha"],
        "warriors": ["Raden Inu Kertapati", "pengawal Daha", "prajurit Kuripan"],
        "kings": ["Raja Daha", "Prabu Kertamarta"],
        "allies": ["Mbok Randa Dadapan", "kakek sakti", "pengawal Daha", "prajurit Kuripan"],
        "military_enemies": ["gerombolan penyamun hutan", "prajurit bayaran Galuh Ajeng"],
        "intriguers": ["Dewi Galuh Ajeng", "nenek sihir", "dayang suruhan Galuh Ajeng"],
        "disguise_pairs": [
            ("Raden Inu Kertapati", "rakyat jelata"),
            ("Raden Panji", "pengembara sederhana"),
            ("Dewi Candrakirana", "keong mas"),
        ],
        "routes": [
            ("Keraton Kuripan", "Keraton Daha"),
            ("Keraton Kuripan", "Desa Dadapan"),
            ("Keraton Daha", "pinggir hutan Daha"),
            ("Desa Dadapan", "Keraton Daha"),
            ("tepi sungai Dadapan", "gubuk Mbok Randa"),
        ],
        "palace_halls": ["balairung Daha", "Keraton Daha", "Keraton Kuripan", "keputren Daha"],
        "nature_spots": ["tepi sungai Dadapan", "hutan pinggiran Daha", "Desa Dadapan", "pinggir sungai Brantas"],
        "locations": ["gubuk Mbok Randa", "tepi sungai Dadapan", "balairung Daha", "hutan pinggiran Daha", "Desa Dadapan"],
        "vehicles": ["kuda kerajaan", "kuda tunggangan", "perahu sungai"],
        "weapons": ["keris pusaka", "tombak penjaga", "tongkat kayu"],
        "physical_items": ["keong mas", "surat dari Daha", "cincin pertunangan", "tempayan tanah liat"],
        "info_topics": ["kabar hilangnya Dewi Candrakirana", "rahasia kutukan nenek sihir", "berita dari Desa Dadapan", "kejahatan Dewi Galuh Ajeng"],
        "couples": [("Raden Inu Kertapati", "Dewi Candrakirana"), ("Raden Panji", "Dewi Sekartaji")],
        "marriage_venues": ["Keraton Daha", "Keraton Kuripan"],
    },
    "cekel_wanengpati": {
        "kingdom": "Kerajaan Daha",
        "kingdoms": ["Kerajaan Daha", "Kerajaan Gegelang", "Kerajaan Jenggala"],
        "heroes": ["Raden Panji", "Raden Inu Kertapati"],
        "heroines": ["Dewi Sekartaji", "Galuh Candrakirana"],
        "warriors": ["Cekel Wanengpati", "Raden Panji", "prajurit Daha", "senapati Gegelang", "Patih Daha"],
        "kings": ["Raja Daha", "Raja Gegelang", "Prabu Lembu Amiluhur"],
        "allies": ["Punta", "Kertala", "prajurit Daha", "senapati Gegelang", "Patih Daha"],
        "military_enemies": ["Raja Lasem", "panglima perang Lasem", "pasukan Lasem", "pasukan Raja Mataun"],
        "intriguers": ["utusan Raja Lasem", "mata-mata Lasem"],
        "disguise_pairs": [
            ("Raden Panji", "Cekel Wanengpati"),
            ("Raden Inu Kertapati", "kesatria pengembara Daha"),
            ("Dewi Sekartaji", "penghuni taman terpencil"),
        ],
        "routes": [
            ("Keraton Jenggala", "Kerajaan Daha"),
            ("Kerajaan Daha", "benteng utara"),
            ("pos penjagaan Daha", "perkemahan Raja Lasem"),
            ("medan laga padang rumput", "Keraton Daha"),
            ("Kerajaan Gegelang", "Kerajaan Daha"),
        ],
        "palace_halls": ["pendapa istana Daha", "balairung Daha", "Keraton Daha", "balairung Gegelang"],
        "nature_spots": ["padang rumput perbatasan", "hutan jati utara", "lembah dekat benteng utara"],
        "locations": ["padang rumput perbatasan", "pos penjagaan Daha", "pendapa istana Daha", "benteng utara", "hutan jati utara"],
        "vehicles": ["kuda perang", "kuda tunggangan", "kereta perang"],
        "weapons": ["keris pusaka", "tombak perang", "panah api", "pedang baja"],
        "physical_items": ["surat ancaman", "panji kemenangan", "gulungan laporan intelijen", "keris pusaka"],
        "info_topics": ["identitas Cekel Wanengpati", "rencana serangan Raja Lasem", "laporan kekuatan musuh", "kabar kemenangan Daha"],
        "couples": [("Raden Inu Kertapati", "Galuh Candrakirana"), ("Raden Panji", "Dewi Sekartaji")],
        "marriage_venues": ["Keraton Daha", "pendapa istana Daha"],
    },
    "panji_laras": {
        "kingdom": "Kerajaan Jenggala",
        "kingdoms": ["Kerajaan Jenggala"],
        "heroes": ["Panji Laras", "Cindelaras"],
        "heroines": ["Permaisuri Jenggala"],
        "warriors": ["Patih Jenggala", "pengawal istana", "prajurit Jenggala"],
        "kings": ["Raden Putra", "Raja Jenggala"],
        "allies": ["Patih Jenggala", "pengawal istana", "prajurit Jenggala", "penasihat tua istana"],
        "military_enemies": ["pengawal suruhan selir", "gerombolan penyamun hutan"],
        "intriguers": ["selir istana", "tabib palsu", "pelayan suruhan selir"],
        "disguise_pairs": [
            ("Panji Laras", "anak rimba pembawa ayam jago"),
            ("Permaisuri Jenggala", "penghuni pondok hutan"),
        ],
        "routes": [
            ("Keraton Jenggala", "hutan belantara"),
            ("hutan belantara", "ibu kota Jenggala"),
            ("pondok hutan", "alun-alun Jenggala"),
            ("hutan belantara", "Keraton Jenggala"),
        ],
        "palace_halls": ["balairung Jenggala", "Keraton Jenggala", "pendapa Jenggala"],
        "nature_spots": ["hutan belantara Jenggala", "desa pinggir hutan", "jalan setapak menuju hutan"],
        "locations": ["alun-alun Jenggala", "pondok di hutan belantara", "balairung Jenggala", "halaman istana Jenggala", "hutan belantara"],
        "vehicles": ["kereta kuda", "tandu kerajaan", "kuda istana"],
        "weapons": ["keris kerajaan", "tombak penjaga", "pedang prajurit"],
        "physical_items": ["ayam jago sakti", "surat titah pengampunan", "cincin permaisuri", "bekal perjalanan"],
        "info_topics": ["kebenaran asal-usul Panji Laras", "fitnah selir istana", "kabar keselamatan Permaisuri Jenggala", "hasil adu ayam kerajaan"],
        "couples": [("Raden Putra", "Permaisuri Jenggala")],
        "marriage_venues": ["Keraton Jenggala", "balairung Jenggala"],
    },
    "panji_wulung": {
        "kingdom": "Kerajaan Sokadana",
        "kingdoms": ["Kerajaan Sokadana", "Kerajaan Cempa"],
        "heroes": ["Raden Panji Wulung", "Panji Wulung"],
        "heroines": ["Putri Andayaningrat"],
        "warriors": ["Raden Panji Wulung", "Patih Lembu Jaya", "prajurit Cempa", "pengawal Sokadana"],
        "kings": ["Prabu Dewakeswari", "Raja Cempa"],
        "allies": ["Janggala", "Janggali", "Patih Lembu Jaya", "prajurit Cempa", "pengawal Sokadana"],
        "military_enemies": ["gerombolan pemberontak", "pasukan perampok hutan", "pasukan senapati pengkhianat"],
        "intriguers": ["selir Sokadana", "senapati pengkhianat"],
        "disguise_pairs": [
            ("Raden Panji Wulung", "pengelana muda dari barat"),
            ("Panji Wulung", "kesatria tak dikenal"),
        ],
        "routes": [
            ("Kerajaan Sokadana", "hutan perbatasan"),
            ("hutan perbatasan", "Kerajaan Cempa"),
            ("Kerajaan Cempa", "Keraton Sokadana"),
            ("istana Sokadana", "pelabuhan Cempa"),
        ],
        "palace_halls": ["balairung Cempa", "pendapa Sokadana", "Keraton Sokadana", "Keraton Cempa"],
        "nature_spots": ["hutan perbatasan", "lembah batu timur", "pesisir pelabuhan Cempa"],
        "locations": ["balairung Cempa", "hutan perbatasan", "pendapa Sokadana", "alun-alun Cempa", "lembah batu"],
        "vehicles": ["kuda perang", "perahu layar", "kereta kerajaan"],
        "weapons": ["keris pusaka", "pedang panjang", "panah baja", "tombak perang"],
        "physical_items": ["surat perdamaian", "pusaka Sokadana", "gulungan surat kerajaan", "keris pusaka"],
        "info_topics": ["fitnah selir Sokadana", "kabar keselamatan Putri Andayaningrat", "kabar pengkhianatan senapati", "berita perdamaian Sokadana"],
        "couples": [("Raden Panji Wulung", "Putri Andayaningrat")],
        "marriage_venues": ["Kerajaan Cempa", "balairung Cempa", "Keraton Sokadana"],
    },
}

POINT_TIMES = [
    "pagi hari",
    "malam hari",
    "waktu fajar",
    "senja hari",
    "tengah malam",
    "siang hari",
    "sore hari",
    "dini hari",
    "malam purnama",
    "esok pagi",
    "akhir pekan itu",
    "awal bulan purnama",
]

START_TIMES = [
    "pagi hari",
    "fajar menyingsing",
    "malam purnama",
    "awal musim kemarau",
    "senja kemarin",
    "dini hari",
]


# ============================================================================
# 3A. GENERATOR SINGLE-EVENT (1 EVENT PER KALIMAT)
# ============================================================================

def gen_movement(r: random.Random, lore: Dict[str, Any]):
    actor = r.choice(lore["heroes"] + lore["allies"][:2] + lore["heroines"][:1])
    src, dst = r.choice(lore["routes"])
    veh = r.choice(lore["vehicles"])
    item = r.choice(lore["physical_items"])
    tm = r.choice(POINT_TIMES)
    variant = r.randint(0, 7)

    if variant == 0:
        trig = r.choice(["berangkat", "pergi"])
        text = f"Pada {tm}, {actor} {trig} dari {src} menuju {dst} dengan menaiki {veh}."
        return text, [E(trig, "MOVEMENT", [(tm, "Time"), (actor, "Agent"), (src, "Source"), (dst, "Destination"), (veh, "Instrument")])]
    elif variant == 1:
        trig = r.choice(["tiba", "datang"])
        text = f"Pada {tm}, {actor} akhirnya {trig} di {dst} setelah perjalanan panjang dari {src}."
        return text, [E(trig, "MOVEMENT", [(tm, "Time"), (actor, "Agent"), (dst, "Destination"), (src, "Source")])]
    elif variant == 2:
        trig = "kembali"
        text = f"Menjelang {tm}, {actor} segera {trig} ke {dst} sambil membawa {item}."
        return text, [E(trig, "MOVEMENT", [(tm, "Time"), (actor, "Agent"), (dst, "Destination"), (item, "Theme")])]
    elif variant == 3:
        trig = "meninggalkan"
        text = f"Tanpa diketahui penjaga, {actor} {trig} {src} pada {tm} ke arah {dst}."
        return text, [E(trig, "MOVEMENT", [(actor, "Agent"), (src, "Source"), (tm, "Time"), (dst, "Destination")])]
    elif variant == 4:
        trig = "mengembara"
        hero = r.choice(lore["heroes"])
        weap = r.choice(lore["weapons"])
        text = f"Pada {tm}, dengan berbekal {weap}, {hero} {trig} dari {src} hingga ke {dst}."
        return text, [E(trig, "MOVEMENT", [(tm, "Time"), (weap, "Instrument"), (hero, "Agent"), (src, "Source"), (dst, "Destination")])]
    elif variant == 5:
        trig = "pulang"
        text = f"Pada {tm}, {actor} memutuskan {trig} menuju {dst} dari {src}."
        return text, [E(trig, "MOVEMENT", [(tm, "Time"), (actor, "Agent"), (dst, "Destination"), (src, "Source")])]
    elif variant == 6:
        trig = "berjalan"
        stm = r.choice(START_TIMES)
        text = f"Sejak {stm}, {actor} {trig} menyusuri jalur menuju {dst} bersama rombongannya."
        return text, [E(trig, "MOVEMENT", [(stm, "Time"), (actor, "Agent"), (dst, "Destination")])]
    else:
        trig = "memasuki"
        hero = r.choice(lore["heroes"] + lore["warriors"][:2])
        text = f"Pada {tm}, {hero} diam-diam {trig} kawasan {dst} dari arah {src}."
        return text, [E(trig, "MOVEMENT", [(tm, "Time"), (hero, "Agent"), (dst, "Destination"), (src, "Source")])]


def gen_search(r: random.Random, lore: Dict[str, Any]):
    seeker = r.choice(lore["heroes"] + lore["warriors"][:2])
    target = r.choice(lore["heroines"] + lore["physical_items"][:2])
    if target == seeker:
        target = lore["heroines"][0]
    loc = r.choice(lore["locations"])
    tm = r.choice(POINT_TIMES)
    stm = r.choice(START_TIMES)
    variant = r.randint(0, 4)

    if variant == 0:
        trig = "mencari"
        text = f"{seeker} dengan gigih {trig} {target} di sekitar {loc} pada {tm}."
        return text, [E(trig, "SEARCH", [(seeker, "Agent"), (target, "Theme"), (loc, "Location"), (tm, "Time")])]
    elif variant == 1:
        trig = "menelusuri"
        text = f"Di kawasan {loc}, {seeker} {trig} jejak {target} sejak {stm}."
        return text, [E(trig, "SEARCH", [(loc, "Location"), (seeker, "Agent"), (f"jejak {target}", "Theme"), (stm, "Time")])]
    elif variant == 2:
        trig = "menyusul"
        ally = r.choice(lore["allies"])
        h = r.choice(lore["heroes"])
        if ally == h:
            ally = lore["allies"][-1]
        text = f"Pada {tm}, {ally} segera {trig} {h} ke arah {loc}."
        return text, [E(trig, "SEARCH", [(tm, "Time"), (ally, "Agent"), (h, "Theme"), (loc, "Destination")])]
    elif variant == 3:
        trig = "melacak"
        text = f"Pada {tm}, {seeker} berusaha {trig} keberadaan {target} di pelosok {loc}."
        return text, [E(trig, "SEARCH", [(tm, "Time"), (seeker, "Agent"), (f"keberadaan {target}", "Theme"), (loc, "Location")])]
    else:
        trig = "menyelidiki"
        text = f"Pada {tm}, secara diam-diam {seeker} {trig} petunjuk mengenai {target} di {loc}."
        return text, [E(trig, "SEARCH", [(tm, "Time"), (seeker, "Agent"), (f"petunjuk mengenai {target}", "Theme"), (loc, "Location")])]


def gen_meeting(r: random.Random, lore: Dict[str, Any]):
    a = r.choice(lore["heroes"] + lore["allies"][:2])
    b = r.choice(lore["kings"] + lore["heroines"])
    if a == b:
        b = lore["kings"][0]
    loc = r.choice(lore["locations"])
    hall = r.choice(lore["palace_halls"])
    tm = r.choice(POINT_TIMES)
    variant = r.randint(0, 4)

    if variant == 0:
        trig = "bertemu"
        text = f"Pada {tm}, {a} {trig} dengan {b} di {loc}."
        return text, [E(trig, "MEETING", [(tm, "Time"), (a, "Agent"), (b, "Patient"), (loc, "Location")])]
    elif variant == 1:
        trig = "menghadap"
        king = r.choice(lore["kings"])
        vis = r.choice([x for x in (lore["heroes"] + lore["allies"]) if x != king])
        text = f"Di {hall}, {vis} {trig} {king} pada {tm}."
        return text, [E(trig, "MEETING", [(hall, "Location"), (vis, "Agent"), (king, "Patient"), (tm, "Time")])]
    elif variant == 2:
        trig = "menyambut"
        king = r.choice(lore["kings"])
        guest = r.choice([x for x in (lore["heroes"] + lore["heroines"]) if x != king])
        text = f"Pada {tm}, {king} dengan ramah {trig} kedatangan {guest} di {hall}."
        return text, [E(trig, "MEETING", [(tm, "Time"), (king, "Agent"), (guest, "Patient"), (hall, "Location")])]
    elif variant == 3:
        trig = "berjumpa"
        text = f"Pada {tm}, tanpa diduga {a} {trig} dengan {b} di sekitar {loc}."
        return text, [E(trig, "MEETING", [(tm, "Time"), (a, "Agent"), (b, "Patient"), (loc, "Location")])]
    else:
        trig = "bersua"
        h1, h2 = r.choice(lore["couples"])
        text = f"Pada {tm}, {h1} akhirnya {trig} kembali dengan {h2} di {loc}."
        return text, [E(trig, "MEETING", [(tm, "Time"), (h1, "Agent"), (h2, "Patient"), (loc, "Location")])]


def gen_communication(r: random.Random, lore: Dict[str, Any]):
    speaker = r.choice(lore["kings"] + lore["heroes"] + lore["allies"][:2])
    rec_pool = [x for x in (lore["allies"] + lore["kings"] + lore["heroines"]) if x != speaker]
    rec = r.choice(rec_pool)
    obj = r.choice(lore["info_topics"])
    loc = r.choice(lore["locations"])
    hall = r.choice(lore["palace_halls"])
    tm = r.choice(POINT_TIMES)
    variant = r.randint(0, 5)

    if variant == 0:
        trig = "memberi tahu"
        text = f"Di {loc}, {speaker} {trig} {rec} mengenai {obj} pada {tm}."
        return text, [E(trig, "COMMUNICATION", [(loc, "Location"), (speaker, "Agent"), (rec, "Recipient"), (obj, "Theme"), (tm, "Time")])]
    elif variant == 1:
        trig = "mengirim pesan"
        dst = r.choice(lore["kingdoms"])
        text = f"Pada {tm}, {speaker} segera {trig} penting kepada {rec} di {dst}."
        return text, [E(trig, "COMMUNICATION", [(tm, "Time"), (speaker, "Agent"), (rec, "Recipient"), (dst, "Destination")])]
    elif variant == 2:
        trig = "menyampaikan"
        text = f"Pada {tm}, {speaker} {trig} {obj} secara langsung kepada {rec} di {hall}."
        return text, [E(trig, "COMMUNICATION", [(tm, "Time"), (speaker, "Agent"), (obj, "Theme"), (rec, "Recipient"), (hall, "Location")])]
    elif variant == 3:
        trig = "bertanya"
        text = f"Pada {tm}, {speaker} {trig} kepada {rec} di {loc} perihal {obj}."
        return text, [E(trig, "COMMUNICATION", [(tm, "Time"), (speaker, "Agent"), (rec, "Recipient"), (loc, "Location"), (obj, "Theme")])]
    elif variant == 4:
        trig = "melaporkan"
        king = r.choice(lore["kings"])
        ally = r.choice([x for x in lore["allies"] if x != king])
        text = f"Pada {tm}, {ally} segera {trig} {obj} kepada {king} di {hall}."
        return text, [E(trig, "COMMUNICATION", [(tm, "Time"), (ally, "Agent"), (obj, "Theme"), (king, "Recipient"), (hall, "Location")])]
    else:
        trig = "mengabarkan"
        text = f"Pada {tm}, {speaker} {trig} {obj} kepada {rec} melalui kurir istana."
        return text, [E(trig, "COMMUNICATION", [(tm, "Time"), (speaker, "Agent"), (obj, "Theme"), (rec, "Recipient"), ("kurir istana", "Instrument")])]


def gen_conflict(r: random.Random, lore: Dict[str, Any]):
    warrior = r.choice(lore["warriors"])
    mil_enemy = r.choice(lore["military_enemies"])
    intr = r.choice(lore["intriguers"])
    victim = r.choice(lore["heroines"] + [lore["heroes"][0]])
    loc = r.choice(lore["locations"])
    hall = r.choice(lore["palace_halls"])
    weap = r.choice(lore["weapons"])
    tm = r.choice(POINT_TIMES)
    stm = r.choice(START_TIMES)
    variant = r.randint(0, 5)

    if variant == 0:
        trig = "menyerang"
        text = f"Pada {tm}, {mil_enemy} {trig} barisan {warrior} di {loc} menggunakan {weap}."
        return text, [E(trig, "CONFLICT", [(tm, "Time"), (mil_enemy, "Agent"), (f"barisan {warrior}", "Patient"), (loc, "Location"), (weap, "Instrument")])]
    elif variant == 1:
        trig = "melawan"
        text = f"Pada {tm}, {warrior} dengan gagah berani {trig} {mil_enemy} di {loc} memakai {weap}."
        return text, [E(trig, "CONFLICT", [(tm, "Time"), (warrior, "Agent"), (mil_enemy, "Patient"), (loc, "Location"), (weap, "Instrument")])]
    elif variant == 2:
        trig = "bertarung"
        text = f"Di {loc}, {warrior} {trig} sengit menghadapi {mil_enemy} sejak {stm}."
        return text, [E(trig, "CONFLICT", [(loc, "Location"), (warrior, "Agent"), (mil_enemy, "Patient"), (stm, "Time")])]
    elif variant == 3:
        trig = "mengepung"
        text = f"{mil_enemy} {trig} wilayah {loc} pada {tm} dengan membawa {weap}."
        return text, [E(trig, "CONFLICT", [(mil_enemy, "Agent"), (loc, "Location"), (tm, "Time"), (weap, "Instrument")])]
    elif variant == 4:
        trig = "menumpas"
        text = f"Pada {tm}, bersama pasukan kerajaan, {warrior} berhasil {trig} {mil_enemy} di {loc}."
        return text, [E(trig, "CONFLICT", [(tm, "Time"), (warrior, "Agent"), (mil_enemy, "Patient"), (loc, "Location")])]
    else:
        trig = r.choice(["memfitnah", "menghalangi"])
        if trig == "memfitnah":
            text = f"Pada {tm}, karena rasa dengki, {intr} {trig} {victim} di lingkungan {hall}."
            return text, [E(trig, "CONFLICT", [(tm, "Time"), (intr, "Agent"), (victim, "Patient"), (hall, "Location")])]
        else:
            text = f"Pada {tm}, {intr} berusaha {trig} langkah {victim} di sekitar {loc}."
            return text, [E(trig, "CONFLICT", [(tm, "Time"), (intr, "Agent"), (victim, "Patient"), (loc, "Location")])]


def gen_disguise(r: random.Random, lore: Dict[str, Any]):
    actor, alias = r.choice(lore["disguise_pairs"])
    loc = r.choice(lore["locations"])
    tm = r.choice(POINT_TIMES)
    if alias == "keong mas":
        text = f"Akibat sihir jahat pada {tm}, {actor} mengubah wujud menjadi {alias} di sekitar {loc}."
        return text, [E("mengubah wujud", "DISGUISE", [(tm, "Time"), (actor, "Agent"), (alias, "Theme"), (loc, "Location")])]

    variant = r.randint(0, 3)
    if variant == 0:
        trig = "menyamar"
        text = f"Pada {tm}, agar jati dirinya tetap tersembunyi, {actor} {trig} sebagai {alias} di {loc}."
        return text, [E(trig, "DISGUISE", [(tm, "Time"), (actor, "Agent"), (alias, "Theme"), (loc, "Location")])]
    elif variant == 1:
        trig = "berganti nama"
        text = f"Sejak tiba di {loc} pada {tm}, {actor} {trig} menjadi {alias}."
        return text, [E(trig, "DISGUISE", [(loc, "Location"), (tm, "Time"), (actor, "Agent"), (alias, "Theme")])]
    elif variant == 2:
        trig = "mengaku"
        rec = r.choice([x for x in (lore["allies"] + lore["kings"]) if x != actor])
        text = f"Di hadapan {rec} di {loc} pada {tm}, {actor} {trig} sebagai {alias}."
        return text, [E(trig, "DISGUISE", [(rec, "Recipient"), (loc, "Location"), (tm, "Time"), (actor, "Agent"), (alias, "Theme")])]
    else:
        trig = "menyamar"
        text = f"Pada {tm}, {actor} memutuskan {trig} dengan memakai busana rakyat biasa di {loc}."
        return text, [E(trig, "DISGUISE", [(tm, "Time"), (actor, "Agent"), ("busana rakyat biasa", "Instrument"), (loc, "Location")])]


def gen_marriage(r: random.Random, lore: Dict[str, Any]):
    h1, h2 = r.choice(lore["couples"])
    venue = r.choice(lore["marriage_venues"])
    tm = r.choice(POINT_TIMES)
    variant = r.randint(0, 3)

    if variant == 0:
        trig = "menikah"
        text = f"Pada {tm}, atas restu sesepuh istana, {h1} akhirnya {trig} dengan {h2} di {venue}."
        return text, [E(trig, "MARRIAGE_RELATION", [(tm, "Time"), (h1, "Agent"), (h2, "Patient"), (venue, "Location")])]
    elif variant == 1:
        trig = "bertunangan"
        text = f"Dalam upacara resmi di {venue}, {h1} dan {h2} resmi {trig} pada {tm}."
        return text, [E(trig, "MARRIAGE_RELATION", [(venue, "Location"), (h1, "Agent"), (h2, "Patient"), (tm, "Time")])]
    elif variant == 2:
        trig = "meminang"
        text = f"Pada {tm}, melalui utusan terhormat, {h1} {trig} {h2} di {venue}."
        return text, [E(trig, "MARRIAGE_RELATION", [(tm, "Time"), (h1, "Agent"), (h2, "Patient"), (venue, "Location")])]
    else:
        trig = "mempersunting"
        text = f"Pada {tm}, dengan penuh kebahagiaan, {h1} {trig} {h2} dalam perayaan megah di {venue}."
        return text, [E(trig, "MARRIAGE_RELATION", [(tm, "Time"), (h1, "Agent"), (h2, "Patient"), (venue, "Location")])]


def gen_emotion(r: random.Random, lore: Dict[str, Any]):
    h1, h2 = r.choice(lore["couples"])
    king = r.choice(lore["kings"])
    antag = r.choice(lore["military_enemies"] + lore["intriguers"])
    loc = r.choice(lore["locations"])
    hall = r.choice(lore["palace_halls"])
    tm = r.choice(POINT_TIMES)
    stm = r.choice(START_TIMES)
    variant = r.randint(0, 5)

    if variant == 0:
        trig = "rindu"
        text = f"Setiap {tm}, {h1} merasa sangat {trig} kepada {h2} saat berada di {loc}."
        return text, [E(trig, "EMOTION_STATE", [(tm, "Time"), (h1, "Agent"), (h2, "Patient"), (loc, "Location")])]
    elif variant == 1:
        trig = "sedih"
        text = f"Pada {tm}, {h2} tampak sangat {trig} ketika mengenang keluarganya di {loc}."
        return text, [E(trig, "EMOTION_STATE", [(tm, "Time"), (h2, "Agent"), (loc, "Location")])]
    elif variant == 2:
        trig = "murka"
        text = f"Pada {tm}, mendengar laporan pengkhianatan itu, {king} sangat {trig} di {hall}."
        return text, [E(trig, "EMOTION_STATE", [(tm, "Time"), (king, "Agent"), (hall, "Location")])]
    elif variant == 3:
        trig = "cemas"
        text = f"Sejak {stm}, {king} merasa sangat {trig} di {hall} memikirkan keselamatan {h2}."
        return text, [E(trig, "EMOTION_STATE", [(stm, "Time"), (king, "Agent"), (hall, "Location"), (h2, "Patient")])]
    elif variant == 4:
        trig = "marah"
        text = f"Pada {tm}, {antag} menjadi sangat {trig} karena rencananya gagal di {loc}."
        return text, [E(trig, "EMOTION_STATE", [(tm, "Time"), (antag, "Agent"), (loc, "Location")])]
    else:
        trig = "gembira"
        text = f"Seluruh penghuni {hall} beserta {king} merasa sangat {trig} pada {tm}."
        return text, [E(trig, "EMOTION_STATE", [(hall, "Location"), (king, "Agent"), (tm, "Time")])]


def gen_discovery(r: random.Random, lore: Dict[str, Any]):
    h1, h2 = r.choice(lore["couples"])
    ally = r.choice(lore["allies"])
    obj = r.choice(lore["physical_items"])
    loc = r.choice(lore["locations"])
    hall = r.choice(lore["palace_halls"])
    tm = r.choice(POINT_TIMES)
    variant = r.randint(0, 4)

    if variant == 0:
        trig = "menemukan"
        text = f"Pada {tm}, {h1} berhasil {trig} {h2} yang berlindung di {loc}."
        return text, [E(trig, "DISCOVERY", [(tm, "Time"), (h1, "Agent"), (h2, "Theme"), (loc, "Location")])]
    elif variant == 1:
        trig = "mengenali"
        text = f"Pada {tm}, di tengah keramaian {loc}, {h1} langsung {trig} sosok {h2}."
        return text, [E(trig, "DISCOVERY", [(tm, "Time"), (loc, "Location"), (h1, "Agent"), (h2, "Theme")])]
    elif variant == 2:
        trig = "menemukan"
        text = f"Pada {tm}, saat menyisir {loc}, {ally} {trig} {obj} yang tertinggal di tanah."
        return text, [E(trig, "DISCOVERY", [(tm, "Time"), (loc, "Location"), (ally, "Agent"), (obj, "Theme")])]
    elif variant == 3:
        trig = "menyadari"
        king = r.choice(lore["kings"])
        text = f"Pada {tm}, {king} akhirnya {trig} tipu daya lawan di {hall}."
        return text, [E(trig, "DISCOVERY", [(tm, "Time"), (king, "Agent"), ("tipu daya lawan", "Theme"), (hall, "Location")])]
    else:
        trig = "ditemukan"
        text = f"Pada {tm}, setelah pencarian panjang, {h2} akhirnya {trig} oleh {ally} di {loc}."
        return text, [E(trig, "DISCOVERY", [(tm, "Time"), (h2, "Theme"), (ally, "Agent"), (loc, "Location")])]


def gen_command(r: random.Random, lore: Dict[str, Any]):
    king = r.choice(lore["kings"])
    rec = r.choice([x for x in (lore["warriors"] + lore["allies"]) if x != king])
    _, dst = r.choice(lore["routes"])
    hall = r.choice(lore["palace_halls"])
    loc = r.choice(lore["locations"])
    obj = r.choice(lore["physical_items"])
    tm = r.choice(POINT_TIMES)
    variant = r.randint(0, 3)

    if variant == 0:
        trig = "memerintahkan"
        text = f"Pada {tm}, {king} {trig} {rec} untuk menjaga keamanan di {loc}."
        return text, [E(trig, "COMMAND_ORDER", [(tm, "Time"), (king, "Agent"), (rec, "Recipient"), (f"menjaga keamanan di {loc}", "Purpose")])]
    elif variant == 1:
        trig = "menitahkan"
        text = f"Di {hall} pada {tm}, {king} {trig} {rec} agar mengawal rombongan menuju {dst}."
        return text, [E(trig, "COMMAND_ORDER", [(hall, "Location"), (tm, "Time"), (king, "Agent"), (rec, "Recipient"), (f"mengawal rombongan menuju {dst}", "Purpose")])]
    elif variant == 2:
        trig = "menugaskan"
        text = f"{king} {trig} {rec} untuk membawa {obj} ke {dst} pada {tm}."
        return text, [E(trig, "COMMAND_ORDER", [(king, "Agent"), (rec, "Recipient"), (f"membawa {obj} ke {dst}", "Purpose"), (tm, "Time")])]
    else:
        trig = "menyuruh"
        text = f"Dengan suara tegas, {king} {trig} {rec} agar menutup gerbang {hall} pada {tm}."
        return text, [E(trig, "COMMAND_ORDER", [(king, "Agent"), (rec, "Recipient"), (f"menutup gerbang {hall}", "Purpose"), (tm, "Time")])]


# ============================================================================
# 3B. GENERATOR TWO-EVENT (2 EVENT DALAM 1 KALIMAT — 14 POLA KAYA VARIASI)
# ============================================================================

def gen_two_event(r: random.Random, lore: Dict[str, Any]):
    h1, h2 = r.choice(lore["couples"])
    king = r.choice(lore["kings"])
    ally = r.choice([x for x in lore["allies"] if x != king])
    warrior = r.choice([x for x in lore["warriors"] if x != king])
    mil_enemy = r.choice(lore["military_enemies"])
    intr = r.choice(lore["intriguers"])
    src, dst = r.choice(lore["routes"])
    loc = r.choice(lore["locations"])
    hall = r.choice(lore["palace_halls"])
    venue = r.choice(lore["marriage_venues"])
    veh = r.choice(lore["vehicles"])
    weap = r.choice(lore["weapons"])
    item = r.choice(lore["physical_items"])
    topic = r.choice(lore["info_topics"])
    tm = r.choice(POINT_TIMES)
    disg_actor, disg_alias = r.choice([p for p in lore["disguise_pairs"] if p[1] != "keong mas"])
    variant = r.randint(0, 13)

    if variant == 0:
        # MOVEMENT + SEARCH
        text = f"Pada {tm}, {h1} berangkat dari {src} ke {dst} untuk mencari {h2}."
        return text, [
            E("berangkat", "MOVEMENT", [(tm, "Time"), (h1, "Agent"), (src, "Source"), (dst, "Destination"), (f"mencari {h2}", "Purpose")]),
            E("mencari", "SEARCH", [(h1, "Agent"), (h2, "Theme")]),
        ]
    elif variant == 1:
        # COMMAND_ORDER + MOVEMENT
        text = f"Pada {tm}, {king} menitahkan {ally} di {hall} untuk berangkat ke {dst}."
        return text, [
            E("menitahkan", "COMMAND_ORDER", [(tm, "Time"), (king, "Agent"), (ally, "Recipient"), (hall, "Location"), (f"berangkat ke {dst}", "Purpose")]),
            E("berangkat", "MOVEMENT", [(ally, "Agent"), (dst, "Destination")]),
        ]
    elif variant == 2:
        # DISGUISE + MOVEMENT
        text = f"Di {loc}, {disg_actor} menyamar sebagai {disg_alias} lalu pergi menuju {dst} pada {tm}."
        return text, [
            E("menyamar", "DISGUISE", [(loc, "Location"), (disg_actor, "Agent"), (disg_alias, "Theme")]),
            E("pergi", "MOVEMENT", [(disg_actor, "Agent"), (dst, "Destination"), (tm, "Time")]),
        ]
    elif variant == 3:
        # COMMUNICATION + MOVEMENT
        text = f"Pada {tm}, {king} mengutus {ally} membawa {item} menuju {dst}."
        return text, [
            E("mengutus", "COMMUNICATION", [(tm, "Time"), (king, "Agent"), (ally, "Recipient")]),
            E("membawa", "MOVEMENT", [(ally, "Agent"), (item, "Theme"), (dst, "Destination")]),
        ]
    elif variant == 4:
        # MEETING + COMMUNICATION
        text = f"Di {hall} pada {tm}, {ally} menghadap {king} untuk menyampaikan {topic}."
        return text, [
            E("menghadap", "MEETING", [(hall, "Location"), (tm, "Time"), (ally, "Agent"), (king, "Patient"), (f"menyampaikan {topic}", "Purpose")]),
            E("menyampaikan", "COMMUNICATION", [(ally, "Agent"), (topic, "Theme"), (king, "Recipient")]),
        ]
    elif variant == 5:
        # EMOTION_STATE + MOVEMENT
        text = f"Karena sangat rindu kepada {h2} pada {tm}, {h1} berangkat meninggalkan {src} menaiki {veh}."
        return text, [
            E("rindu", "EMOTION_STATE", [(h2, "Patient"), (tm, "Time"), (h1, "Agent")]),
            E("berangkat", "MOVEMENT", [(h1, "Agent"), (src, "Source"), (veh, "Instrument")]),
        ]
    elif variant == 6:
        # DISCOVERY + EMOTION_STATE
        text = f"Setelah menemukan {h2} di {loc} pada {tm}, {h1} merasa sangat gembira."
        return text, [
            E("menemukan", "DISCOVERY", [(h2, "Theme"), (loc, "Location"), (tm, "Time"), (h1, "Agent")]),
            E("gembira", "EMOTION_STATE", [(h1, "Agent")]),
        ]
    elif variant == 7:
        # COMMAND_ORDER + CONFLICT
        text = f"Pada {tm}, {king} memerintahkan {warrior} agar melawan {mil_enemy} di {loc} dengan {weap}."
        return text, [
            E("memerintahkan", "COMMAND_ORDER", [(tm, "Time"), (king, "Agent"), (warrior, "Recipient"), (f"melawan {mil_enemy}", "Purpose")]),
            E("melawan", "CONFLICT", [(warrior, "Agent"), (mil_enemy, "Patient"), (loc, "Location"), (weap, "Instrument")]),
        ]
    elif variant == 8:
        # SEARCH + DISCOVERY
        text = f"Setelah menelusuri kawasan {loc} pada {tm}, {ally} berhasil menemukan {item}."
        return text, [
            E("menelusuri", "SEARCH", [(loc, "Location"), (tm, "Time"), (ally, "Agent")]),
            E("menemukan", "DISCOVERY", [(ally, "Agent"), (item, "Theme")]),
        ]
    elif variant == 9:
        # CONFLICT + EMOTION_STATE
        text = f"Ketika {intr} memfitnah {h2} di {hall} pada {tm}, {h1} menjadi sangat marah."
        return text, [
            E("memfitnah", "CONFLICT", [(intr, "Agent"), (h2, "Patient"), (hall, "Location"), (tm, "Time")]),
            E("marah", "EMOTION_STATE", [(h1, "Agent")]),
        ]
    elif variant == 10:
        # DISCOVERY + MARRIAGE_RELATION
        text = f"Sesudah mengenali jati diri {h2} di {loc} pada {tm}, {h1} akhirnya menikah dengannya di {venue}."
        evs = [
            E("mengenali", "DISCOVERY", [(f"jati diri {h2}", "Theme"), (loc, "Location"), (tm, "Time"), (h1, "Agent")]),
            E("menikah", "MARRIAGE_RELATION", [(h1, "Agent"), (venue, "Location")]),
        ]
        return text, evs
    elif variant == 11:
        # MEETING + COMMAND_ORDER
        text = f"Saat menyambut {warrior} di {hall} pada {tm}, {king} menugaskan penjagaan wilayah perbatasan."
        return text, [
            E("menyambut", "MEETING", [(warrior, "Patient"), (hall, "Location"), (tm, "Time"), (king, "Agent")]),
            E("menugaskan", "COMMAND_ORDER", [(king, "Agent"), ("penjagaan wilayah perbatasan", "Purpose")]),
        ]
    elif variant == 12:
        # DISGUISE + SEARCH
        text = f"Pada {tm}, {disg_actor} berganti nama menjadi {disg_alias} untuk menyelidiki {topic} di {loc}."
        return text, [
            E("berganti nama", "DISGUISE", [(tm, "Time"), (disg_actor, "Agent"), (disg_alias, "Theme")]),
            E("menyelidiki", "SEARCH", [(disg_actor, "Agent"), (topic, "Theme"), (loc, "Location")]),
        ]
    else:
        # CONFLICT + MOVEMENT
        text = f"Setelah menumpas {mil_enemy} di {loc} memakai {weap} pada {tm}, {warrior} kembali menuju {dst}."
        return text, [
            E("menumpas", "CONFLICT", [(mil_enemy, "Patient"), (loc, "Location"), (weap, "Instrument"), (tm, "Time"), (warrior, "Agent")]),
            E("kembali", "MOVEMENT", [(warrior, "Agent"), (dst, "Destination")]),
        ]


# ============================================================================
# 3C. GENERATOR THREE-EVENT (3 EVENT DALAM 1 KALIMAT — 8 POLA NARATIF PANJI)
# ============================================================================

def gen_three_event(r: random.Random, lore: Dict[str, Any]):
    h1, h2 = r.choice(lore["couples"])
    king = r.choice(lore["kings"])
    ally = r.choice([x for x in lore["allies"] if x != king])
    warrior = r.choice([x for x in lore["warriors"] if x != king])
    mil_enemy = r.choice(lore["military_enemies"])
    src, dst = r.choice(lore["routes"])
    loc = r.choice(lore["locations"])
    hall = r.choice(lore["palace_halls"])
    venue = r.choice(lore["marriage_venues"])
    weap = r.choice(lore["weapons"])
    topic = r.choice(lore["info_topics"])
    tm = r.choice(POINT_TIMES)
    disg_actor, disg_alias = r.choice([p for p in lore["disguise_pairs"] if p[1] != "keong mas"])
    variant = r.randint(0, 7)

    if variant == 0:
        # EMOTION_STATE + MOVEMENT + SEARCH
        text = f"Pada {tm}, {h1} merasa sangat rindu kepada {h2} sehingga berangkat dari {src} menuju {dst} untuk mencari sang kekasih."
        return text, [
            E("rindu", "EMOTION_STATE", [(tm, "Time"), (h1, "Agent"), (h2, "Patient")]),
            E("berangkat", "MOVEMENT", [(h1, "Agent"), (src, "Source"), (dst, "Destination")]),
            E("mencari", "SEARCH", [(h1, "Agent"), ("sang kekasih", "Theme")]),
        ]
    elif variant == 1:
        # MEETING + COMMUNICATION + COMMAND_ORDER
        text = f"Di {hall}, {ally} menghadap {king} pada {tm} untuk melaporkan {topic}, lalu baginda memerintahkan siaga penuh."
        return text, [
            E("menghadap", "MEETING", [(hall, "Location"), (ally, "Agent"), (king, "Patient"), (tm, "Time")]),
            E("melaporkan", "COMMUNICATION", [(ally, "Agent"), (topic, "Theme"), (king, "Recipient")]),
            E("memerintahkan", "COMMAND_ORDER", [("baginda", "Agent"), ("siaga penuh", "Purpose")]),
        ]
    elif variant == 2:
        # COMMAND_ORDER + MOVEMENT + CONFLICT
        text = f"Pada {tm}, {king} menitahkan {warrior} supaya pergi ke {loc} dan melawan {mil_enemy} menggunakan {weap}."
        return text, [
            E("menitahkan", "COMMAND_ORDER", [(tm, "Time"), (king, "Agent"), (warrior, "Recipient")]),
            E("pergi", "MOVEMENT", [(warrior, "Agent"), (loc, "Destination")]),
            E("melawan", "CONFLICT", [(warrior, "Agent"), (mil_enemy, "Patient"), (loc, "Location"), (weap, "Instrument")]),
        ]
    elif variant == 3:
        # DISGUISE + MOVEMENT + SEARCH
        text = f"Pada {tm}, {disg_actor} menyamar sebagai {disg_alias}, kemudian berjalan dari {src} menuju {dst} guna melacak {topic}."
        return text, [
            E("menyamar", "DISGUISE", [(tm, "Time"), (disg_actor, "Agent"), (disg_alias, "Theme")]),
            E("berjalan", "MOVEMENT", [(disg_actor, "Agent"), (src, "Source"), (dst, "Destination")]),
            E("melacak", "SEARCH", [(disg_actor, "Agent"), (topic, "Theme")]),
        ]
    elif variant == 4:
        # MOVEMENT + DISCOVERY + EMOTION_STATE
        text = f"Ketika tiba di {loc} pada {tm}, {h1} akhirnya menemukan {h2} sehingga mereka merasa sangat gembira."
        return text, [
            E("tiba", "MOVEMENT", [(loc, "Destination"), (tm, "Time"), (h1, "Agent")]),
            E("menemukan", "DISCOVERY", [(h1, "Agent"), (h2, "Theme"), (loc, "Location")]),
            E("gembira", "EMOTION_STATE", [("mereka", "Agent")]),
        ]
    elif variant == 5:
        # COMMUNICATION + EMOTION_STATE + COMMAND_ORDER
        text = f"Setelah {ally} mengabarkan {topic} di {hall} pada {tm}, {king} merasa cemas lalu menyuruh penjaga gerbang bersiaga."
        return text, [
            E("mengabarkan", "COMMUNICATION", [(ally, "Agent"), (topic, "Theme"), (hall, "Location"), (tm, "Time")]),
            E("cemas", "EMOTION_STATE", [(king, "Agent")]),
            E("menyuruh", "COMMAND_ORDER", [(king, "Agent"), ("penjaga gerbang", "Recipient"), ("bersiaga", "Purpose")]),
        ]
    elif variant == 6:
        # CONFLICT + CONFLICT + MOVEMENT
        text = f"Pada {tm}, {mil_enemy} menyerang {loc}, namun {warrior} sigap bertarung memakai {weap} hingga lawan mundur kembali ke perkemahan."
        return text, [
            E("menyerang", "CONFLICT", [(tm, "Time"), (mil_enemy, "Agent"), (loc, "Location")]),
            E("bertarung", "CONFLICT", [(warrior, "Agent"), (weap, "Instrument")]),
            E("kembali", "MOVEMENT", [("lawan", "Agent"), ("perkemahan", "Destination")]),
        ]
    else:
        # DISCOVERY + MEETING + MARRIAGE_RELATION
        other_kings = [k for k in lore["kings"] if k != h1 and k != h2]
        elder = r.choice(other_kings) if other_kings else "sesepuh keraton"
        text = f"Sesudah mengenali sosok {h2} pada {tm}, {h1} bertemu dengan {elder} di {venue} sebelum resmi mempersunting pujaan hatinya."
        return text, [
            E("mengenali", "DISCOVERY", [(f"sosok {h2}", "Theme"), (tm, "Time"), (h1, "Agent")]),
            E("bertemu", "MEETING", [(h1, "Agent"), (elder, "Patient"), (venue, "Location")]),
            E("mempersunting", "MARRIAGE_RELATION", [(h1, "Agent"), ("pujaan hatinya", "Patient")]),
        ]


# ============================================================================
# 3D. GENERATOR NON-EVENT (0 EVENT)
# ============================================================================

def gen_non_event(r: random.Random, lore: Dict[str, Any]):
    hall = r.choice(lore["palace_halls"])
    spot = r.choice(lore["nature_spots"])
    kingdom = r.choice(lore["kingdoms"])
    king = r.choice(lore["kings"])
    hero = r.choice(lore["heroes"])
    heroine = r.choice(lore["heroines"])
    tm = r.choice(POINT_TIMES)
    templates = [
        f"Pada {tm}, suasana di sekitar {hall} tampak begitu tenang dan damai di bawah sinar rembulan.",
        f"Alunan gamelan yang lembut terdengar dari dalam {hall} hingga ke pelataran pada {tm}.",
        f"{kingdom} dikenal makmur dan tenteram selama masa pemerintahan {king}.",
        f"Bunga melati dan kenanga bermekaran harum di taman sekitar {hall} setiap {tm}.",
        f"Pada {tm}, angin berembus pelan menyapu pepohonan beringin di kawasan {spot}.",
        f"Nama {hero} masyhur di seluruh {kingdom} sebagai kesatria yang santun dan berbudi luhur.",
        f"Keanggunan serta kelembutan tutur kata {heroine} dikagumi oleh rakyat {kingdom}.",
        f"Cahaya langit pada {tm} memayungi atap kayu {hall} dan gerbang batu keraton.",
        f"Aliran air jernih di dekat {spot} menjadi sumber penghidupan bagi penduduk desa.",
        f"Di sudut {hall}, para dayang merangkai janur kuning dan kembang melati pada {tm}.",
        f"Kabut tipis menyelimuti pepohonan rimbun di sekitar {spot} pada {tm}.",
        f"Ukiran halus pada tiang utama {hall} mencerminkan keindahan seni budaya Jawa klasik.",
    ]
    return r.choice(templates), []


# ============================================================================
# 4. BUILDER 2.000 KALIMAT (KUOTA PASTI PER DOC_ID -> SUPPORT TEST ~515!)
# ============================================================================

def build_dataset(target_total: int = 2000, seed: int = 2026) -> List[Dict[str, Any]]:
    """
    Membangun tepat `target_total` (default 2.000) kalimat unik di 40 doc_id (50 kalimat/doc_id).
    Kuota per doc_id (untuk 50 kalimat/doc_id):
      - 2 kalimat 0-event  =  0 event
      - 18 kalimat 1-event = 18 event
      - 22 kalimat 2-event = 44 event
      - 8 kalimat 3-event  = 24 event
      Total per doc_id = 50 kalimat, ~86 event -> 2.000 kalimat, ~3.440 event total!
      Pada Test Set 15% (300 kalimat), support Trigger Detection = ~515 (500-an).
    """
    r = random.Random(seed)
    lakon_names = list(LAKON_LORE.keys())  # 10 lakon
    docs: Dict[str, List[Dict[str, Any]]] = {
        f"{lakon}_{b:02d}": [] for lakon in lakon_names for b in range(1, 5)
    }
    seen_texts = set()

    for doc_id, text, events in HANDCRAFTED:
        row = make_row(doc_id, text, events)
        warns, conf = validate_example(row)
        if warns or conf:
            raise RuntimeError(f"Handcrafted gagal validasi: {warns}, conf={conf} -> {text}")
        low = row["text"].lower()
        if low not in seen_texts:
            seen_texts.add(low)
            docs[doc_id].append(row)

    single_generators = [
        (gen_movement, 11),
        (gen_search, 10),
        (gen_meeting, 10),
        (gen_communication, 10),
        (gen_conflict, 10),
        (gen_disguise, 10),
        (gen_marriage, 9),
        (gen_emotion, 10),
        (gen_discovery, 10),
        (gen_command, 10),
    ]
    single_funcs = [g for g, _ in single_generators]
    single_weights = [w for _, w in single_generators]

    per_doc_target = target_total // len(docs)  # 50 kalimat per doc_id (untuk 2.000 total)
    q0 = max(1, round(per_doc_target * 0.04))   # 2
    q1 = round(per_doc_target * 0.36)           # 18
    q2 = round(per_doc_target * 0.44)           # 22

    for doc_id in sorted(docs.keys()):
        lakon = doc_id.rsplit("_", 1)[0]
        lore = LAKON_LORE[lakon]

        cur_counts = collections.Counter(len(x["events"]) for x in docs[doc_id])
        need_0 = max(0, q0 - cur_counts[0])
        need_1 = max(0, q1 - cur_counts[1])
        need_2 = max(0, q2 - cur_counts[2])
        need_3 = max(0, per_doc_target - len(docs[doc_id]) - need_0 - need_1 - need_2)

        plan: List[Tuple[int, Any]] = (
            [(0, "non_event")] * need_0
            + [(1, "single")] * need_1
            + [(2, "two")] * need_2
            + [(3, "three")] * need_3
        )
        # Jika ada sisa karena pembulatan, isi dengan 2-event
        while len(docs[doc_id]) + len(plan) < per_doc_target:
            plan.append((2, "two"))

        for _, mode in plan:
            attempts = 0
            while True:
                attempts += 1
                if attempts > 10000:
                    raise RuntimeError(f"Terlalu banyak percobaan untuk {doc_id} pada mode {mode}")
                if mode == "non_event":
                    text, events = gen_non_event(r, lore)
                elif mode == "single":
                    fn = r.choices(single_funcs, weights=single_weights, k=1)[0]
                    text, events = fn(r, lore)
                elif mode == "two":
                    text, events = gen_two_event(r, lore)
                else:
                    text, events = gen_three_event(r, lore)

                row = make_row(doc_id, text, events)
                low = row["text"].lower()
                if low in seen_texts:
                    continue
                warns, conf = validate_example(row)
                if warns or conf:
                    continue
                seen_texts.add(low)
                docs[doc_id].append(row)
                break

    all_rows: List[Dict[str, Any]] = []
    for doc_id in sorted(docs.keys()):
        all_rows.extend(docs[doc_id])

    assert len(all_rows) == target_total, f"Expected {target_total}, got {len(all_rows)}"
    return all_rows


def build_mongodb_documents(raw_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    global_counts = collections.Counter(
        ev["event_type"] for row in raw_rows for ev in row.get("events", [])
    )
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    docs: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows, start=1):
        sid = f"panji_{idx:04d}"
        doc_id = row.get("doc_id") or f"cerita_{idx:04d}"
        lakon = doc_id.rsplit("_", 1)[0] if "_" in doc_id else doc_id
        events = row.get("events", [])
        ets = [ev["event_type"] for ev in events]
        primary_et = "NO_EVENT" if not ets else min(ets, key=lambda et: (global_counts[et], et))
        docs.append(
            {
                "_id": sid,
                "sentence_id": sid,
                "doc_id": doc_id,
                "lakon": lakon,
                "text": row["text"],
                "events": events,
                "event_types": sorted(set(ets)),
                "primary_event_type": primary_et,
                "num_events": len(events),
                "is_multi_event": len(events) > 1,
                "schema_version": "2.0",
                "created_at": now_iso,
            }
        )
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 2.000 kalimat Cerita Panji (support Test Trigger ~515) + ekspor MongoDB."
    )
    parser.add_argument("--total", type=int, default=2000, help="Jumlah kalimat target (default: 2000)")
    parser.add_argument("--seed-num", type=int, default=2026, help="Random seed generator (default: 2026)")
    parser.add_argument(
        "--uri",
        type=str,
        default=os.environ.get("MONGO_URI", ""),
        help="Opsional: MongoDB URI jika ingin langsung replace panji_event_db.annotated_events",
    )
    parser.add_argument("--seed", action="store_true", help="Unggah langsung ke MongoDB menggunakan --uri")
    args = parser.parse_args()

    rows = build_dataset(target_total=args.total, seed=args.seed_num)
    total_events = sum(len(x["events"]) for x in rows)

    jsonl_path = BASE_DIR / "panji_event_annotations.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    mongo_dir = BASE_DIR / "mongodb"
    mongo_dir.mkdir(parents=True, exist_ok=True)
    mongo_docs = build_mongodb_documents(rows)

    (mongo_dir / "annotated_events.json").write_text(
        json.dumps(mongo_docs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (mongo_dir / "annotated_events_mongoimport.jsonl").open("w", encoding="utf-8") as f:
        for d in mongo_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"[OK] Berhasil membuat {len(rows)} kalimat ({total_events} total event, estimasi support Test 15% = ~{round(total_events * 0.15)})")
    print(f"     - {jsonl_path}")
    print(f"     - {mongo_dir / 'annotated_events.json'}")
    print(f"     - {mongo_dir / 'annotated_events_mongoimport.jsonl'}")

    if args.seed and args.uri:
        from pymongo import ASCENDING, MongoClient

        client = MongoClient(args.uri)
        col = client["panji_event_db"]["annotated_events"]
        col.delete_many({})
        for i in range(0, len(mongo_docs), 500):
            col.insert_many(mongo_docs[i : i + 500], ordered=True)
        col.create_index([("sentence_id", ASCENDING)], unique=True)
        col.create_index([("primary_event_type", ASCENDING)])
        print(f"[OK] MongoDB `panji_event_db.annotated_events` diperbarui -> {col.count_documents({})} dokumen.")
        client.close()


if __name__ == "__main__":
    main()
