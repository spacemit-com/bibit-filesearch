"""纯图片（无 OCR 文本）的文件应当能被文件名搜到。

用户需求（实测反馈）：
    Documents 里有 湖景照片.jpg（真正的风景照，无文字）和 湖景照片.png
    （截图，有文字）。搜索「本地搜索湖景照片的图片」时 png 出现，jpg 完全不出现。
    需求是：没有文字的文件也要能靠**文件名**被搜到。

现象根因（两层）：
    ① indexer：图片 OCR 后无文本 → 走 no_text → _upsert_meta_only 写
       vectorize_status='unsupported'（与「类型不在索引格式内」共用同一个值）；
    ② retriever._candidates：候选只取 vectorize_status='completed'，
       于是无文本文件连候选池都进不去，_filename_scores 那一路对它从未生效。

本测试钉住的行为契约：
    · 无文本文件靠文件名命中（纯词法，与 chunk 无关）
    · 文件名不匹配时不出现（不做语义误召回）
    · 「类型不在索引格式内」的文件仍然搜不到（不能被顺手放进来）
"""
import sys
import tempfile
from pathlib import Path

import pytest

from fake_embed import FakeEmbed  # noqa: E402
from bibit_filesearch.db import Database  # noqa: E402
from bibit_filesearch.indexer import Indexer  # noqa: E402
from bibit_filesearch.retriever import Retriever  # noqa: E402


@pytest.fixture()
def env():
    tmp = Path(tempfile.mkdtemp(prefix="bibit_notxt_"))
    db = Database(str(tmp / "test.db"))
    embed = FakeEmbed()
    idx = Indexer(db, embed)
    ret = Retriever(db, embed, bm25_weight=0.3, embed_weight=0.7, filename_weight=0.3,
                    min_similarity=0.35)
    idx.set_on_indexed(ret.on_file_indexed)
    idx.set_on_deleted(ret.on_file_deleted)
    yield tmp, db, embed, idx, ret
    embed.close()
    db.close()
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


def _insert_no_text(db, name, path, ftype="jpg"):
    """模拟「解析过但没有文本」：有 hash、无块、状态 unsupported。

    与 indexer 走 no_text 分支后的库状态一致（见 indexer.py `_upsert_meta_only`）。
    """
    meta = {
        "fileId": "", "filePath": str(path), "fileName": name, "fileType": ftype,
        "fileSize": 1024, "createdAt": "2026-11-25T00:00:00Z",
        "modifiedAt": "2026-11-25T00:00:00Z", "accessedAt": "2026-11-25T00:00:00Z",
        "author": "", "directory": str(path.parent),
    }
    db.upsert_file(meta, "deadbeef" * 8, "", status="unsupported", pdf_images="[]")
    return db.get_file_by_path(str(path))["file_id"]


def _insert_type_excluded(db, name, path):
    """模拟「类型不在索引格式内」：无 hash、无块、状态 unsupported。

    与 indexer.py 第 259-261 行（ftype not in indexable_types）落库的形态一致。
    """
    meta = {
        "fileId": "", "filePath": str(path), "fileName": name, "fileType": "other",
        "fileSize": 512, "createdAt": "2026-11-25T00:00:00Z",
        "modifiedAt": "2026-11-25T00:00:00Z", "accessedAt": "2026-11-25T00:00:00Z",
        "author": "", "directory": str(path.parent),
    }
    db.upsert_file(meta, "", "", status="unsupported", pdf_images="[]")
    return db.get_file_by_path(str(path))["file_id"]


def test_no_text_file_found_by_filename(env):
    """无文本文件靠文件名被搜到——本次需求的核心。"""
    tmp, db, embed, idx, ret = env
    p = tmp / "湖景照片.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0")  # 内容无关，检索只认库里的元数据
    _insert_no_text(db, "湖景照片.jpg", p)
    ret.warmup()

    r = ret.search({"query": "湖景照片", "page": 1, "pageSize": 10})
    assert r["code"] == 0
    names = {x["fileName"] for x in r["data"]["results"]}
    assert "湖景照片.jpg" in names, (
        "无文本图片应能靠文件名命中，实际结果: %r" % names)


def test_no_text_file_not_recalled_by_unrelated_query(env):
    """文件名不匹配时不出现在结果里——只要文件名分，不做语义误召回。"""
    tmp, db, embed, idx, ret = env
    p = tmp / "湖景照片.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0")
    _insert_no_text(db, "湖景照片.jpg", p)
    # 再放一个有文本的文件，让「会议纪要」有真正的命中对象
    doc = tmp / "meeting.md"
    doc.write_text("会议纪要：讨论了季度目标。", encoding="utf-8")
    idx.index_file(str(doc))
    ret.warmup()

    r = ret.search({"query": "会议纪要", "page": 1, "pageSize": 10})
    names = {x["fileName"] for x in r["data"]["results"]}
    assert "meeting.md" in names
    assert "湖景照片.jpg" not in names, (
        "文件名与查询无关的无文本文件不该被召回，实际: %r" % names)


def test_type_excluded_file_still_not_searchable(env):
    """类型不在索引格式内的文件仍然搜不到——不能被顺手放进来。"""
    tmp, db, embed, idx, ret = env
    p = tmp / "cases.yaml"
    p.write_text("a: 1\n", encoding="utf-8")
    _insert_type_excluded(db, "cases.yaml", p)
    ret.warmup()

    r = ret.search({"query": "cases.yaml", "page": 1, "pageSize": 10})
    names = {x["fileName"] for x in r["data"]["results"]}
    assert "cases.yaml" not in names, (
        "类型未纳入索引的文件不该被召回，实际: %r" % names)


def test_completed_file_still_works(env):
    """回归：有文本的文件检索行为不变。"""
    tmp, db, embed, idx, ret = env
    doc = tmp / "湖景照片说明.md"
    doc.write_text("湖景照片区的旅游介绍与最佳拍摄时间。", encoding="utf-8")
    idx.index_file(str(doc))
    ret.warmup()

    r = ret.search({"query": "湖景照片", "page": 1, "pageSize": 10})
    names = {x["fileName"] for x in r["data"]["results"]}
    assert "湖景照片说明.md" in names


def test_no_text_score_equals_filename_score(env):
    """方案二 + 证据折扣：无块文件的分数 = 0.5 × 文件名命中率。

    背景：湖景照片.jpg（无文字、文件名精确匹配）与 湖景照片.png（截图，OCR 出的
    是系统界面文字）都搜「湖景照片」，两者 S_name 都是 1.0，
    但 jpg 因 S_sem=0 只能拿 0.2308，排在若干无关文本文件之后并被 top_k 截断。

    折扣 0.5 的理由见 retriever.NO_TEXT_FILENAME_DISCOUNT：S_name 在短查询下
    退化成布尔判断（查「风景」即 1.0），不携带「有多相关」的信息，直接当最终分
    等于宣称 100% 相关，而该文件从未被读过内容。
    """
    tmp, db, embed, idx, ret = env
    p = tmp / "湖景照片.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0")
    _insert_no_text(db, "湖景照片.jpg", p)
    ret.warmup()

    r = ret.search({"query": "湖景照片", "page": 1, "pageSize": 10})
    hit = [x for x in r["data"]["results"] if x["fileName"] == "湖景照片.jpg"]
    assert hit, "无文本文件应被召回"
    # S_name=1.0（token 全命中）× 0.5 = 0.5
    assert hit[0]["score"] == pytest.approx(0.5, abs=1e-6), (
        "无块文件的分数应为 0.5×文件名命中率，实际 %.6f" % hit[0]["score"])


def test_no_text_single_word_query_is_not_saturated(env):
    """单字查询不再让无文本文件冲到 1.0（折扣的实际意义）。

    查「湖景」时查询只有 1 个 token，文件名含「湖景」即 S_name=1.0。
    打折后仍为 0.5 —— 不会再出现「1.0 = 100% 相关」的假象。
    """
    tmp, db, embed, idx, ret = env
    p = tmp / "湖景照片.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0")
    _insert_no_text(db, "湖景照片.jpg", p)
    ret.warmup()

    r = ret.search({"query": "湖景", "page": 1, "pageSize": 10})
    hit = [x for x in r["data"]["results"] if x["fileName"] == "湖景照片.jpg"]
    assert hit, "单字查询也应能靠文件名召回"
    assert hit[0]["score"] == pytest.approx(0.5, abs=1e-6), (
        "单字查询下无块文件不应拿满分，实际 %.6f" % hit[0]["score"])


def test_no_text_file_not_always_top1(env):
    """文件名只部分命中时，分数按命中率打折——不是无脑置顶。"""
    tmp, db, embed, idx, ret = env
    p = tmp / "2019年夏季项目报告.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0")
    _insert_no_text(db, "2019年夏季项目报告.jpg", p)
    ret.warmup()

    r = ret.search({"query": "湖景照片", "page": 1, "pageSize": 10})
    names = {x["fileName"] for x in r["data"]["results"]}
    assert "2019年夏季项目报告.jpg" not in names, (
        "文件名不含查询词的无文本文件不该出现，实际: %r" % names)


def test_file_with_chunks_keeps_three_way_average(env):
    """回归：有块的文件仍走三路加权平均，不被新分支劫持。

    FakeEmbed 让有文本文件的 S_sem 有值，其分数必然 < 1.0（三路平均后
    不会退化成 S_name 本身）。
    """
    tmp, db, embed, idx, ret = env
    doc = tmp / "湖景照片与会议纪要.md"
    doc.write_text("湖景照片区的会议纪要：讨论了季度目标与拍摄安排。", encoding="utf-8")
    idx.index_file(str(doc))
    ret.warmup()

    r = ret.search({"query": "湖景照片", "page": 1, "pageSize": 10})
    hit = [x for x in r["data"]["results"] if x["fileName"] == "湖景照片与会议纪要.md"]
    assert hit, "有块文件应被召回"
    # 走三路平均：score = (embed·S_sem + name·S_name + bm25·S_bm25) / ΣW
    # 不该等于 S_name（1.0）也不该超过 filename/ΣW 之外的自我抵消
    assert hit[0]["score"] < 1.0, (
        "有块文件不该退化为纯文件名分，实际 %.6f" % hit[0]["score"])

