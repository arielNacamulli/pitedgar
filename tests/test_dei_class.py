"""Class-dimensioned cover-page share counts from FSNDS archives — no network.

The fixtures under ``fixtures/fsnds/`` are verbatim rows of SEC Financial
Statement and Notes archives (``sub.tsv``, ``num.tsv``, ``dim.tsv``):

- ``2024_10``: Alphabet's 10-Q filed 2024-10-30 (Class A 5,843M, Class B 864M,
  Class C 5,534M, as of 2024-10-22) and Erie's 10-Q filed 2024-10-31 (Class A
  46,189,068, Class B 2,542, as of 2024-10-25);
- ``2011q2``: Berkshire's 10-Q filed 2011-05-06, whose undimensioned count
  (941,481) is Class A only, next to Class A 941,481 and Class B 1,061,009,224
  (as of 2011-04-29).

The as-of dates are the cover pages' (EDGAR R1.htm), not derived from the rows.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from pitedgar import dei_class

FIXTURES = Path(__file__).parent / "fixtures" / "fsnds"


def archive(tmp_path: Path, name: str) -> Path:
    """Zip a fixture directory the way SEC ships an FSNDS archive."""
    path = tmp_path / f"{name}_notes.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for member in sorted((FIXTURES / name).glob("*.tsv")):
            zf.write(member, member.name)
    return path


def synthetic(
    tmp_path: Path, num_rows: list[str], dims: dict[str, str], name: str = "x", footnote: str = ""
) -> Path:
    """An FSNDS archive with one 10-K (CIK 42, filed 2020-02-28) and the given num rows.

    Each num row is ``tag version ddate uom dimh dimn value datp``, space-separated;
    a value of ``nil`` is an empty one. ``footnote`` goes verbatim into every row.
    """
    fixture = FIXTURES / "2024_10"
    sub_header = (fixture / "sub.tsv").read_text().splitlines()[0].split("\t")
    sub = dict.fromkeys(sub_header, "")
    sub.update(adsh="0000000042-20-000001", cik="42", form="10-K", period="20191231", filed="20200228")
    num_header = (fixture / "num.tsv").read_text().splitlines()[0].split("\t")
    nums = []
    for row in num_rows:
        tag, version, ddate, uom, dimh, dimn, value, datp = row.split(" ")
        fact = dict.fromkeys(num_header, "")
        fact.update(
            adsh=sub["adsh"],
            tag=tag,
            version=version,
            ddate=ddate,
            qtrs="0",
            uom=uom,
            dimh=dimh,
            iprx="0",
            value="" if value == "nil" else value,
            footnote=footnote,
            dimn=dimn,
            datp=datp,
        )
        nums.append("\t".join(fact.values()))
    path = tmp_path / f"{name}_notes.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("sub.tsv", "\t".join(sub_header) + "\n" + "\t".join(sub.values()) + "\n")
        zf.writestr("num.tsv", "\n".join(["\t".join(num_header), *nums]) + "\n")
        dim_rows = [f"{h}\t{segments}\t0" for h, segments in dims.items()]
        zf.writestr("dim.tsv", "\n".join(["dimhash\tsegments\tsegt", *dim_rows]) + "\n")
    return path


def counts(df: pd.DataFrame, cik: str) -> dict[str | None, float]:
    rows = df[df["cik"] == cik]
    return {(None if pd.isna(m) else m): v for m, v in zip(rows["member"], rows["val"], strict=True)}


class TestExtractCoverShares:
    def test_alphabet_has_its_three_classes_as_of_the_cover_date(self, tmp_path):
        df = dei_class.extract_cover_shares(archive(tmp_path, "2024_10"))
        googl = df[df["cik"] == "0001652044"]
        assert counts(df, "0001652044") == {
            "CommonClassA": 5_843_000_000.0,
            "CommonClassB": 864_000_000.0,
            "CapitalClassC": 5_534_000_000.0,
        }
        assert set(googl["axis"]) == {"ClassOfStock"}
        assert set(googl["accession"]) == {"0001652044-24-000118"}
        assert set(googl["form"]) == {"10-Q"}
        assert set(googl["filed"]) == {pd.Timestamp("2024-10-30")}
        assert set(googl["period"]) == {pd.Timestamp("2024-09-30")}
        assert set(googl["end"]) == {pd.Timestamp("2024-10-22")}

    def test_erie_has_both_classes_from_the_same_archive(self, tmp_path):
        df = dei_class.extract_cover_shares(archive(tmp_path, "2024_10"))
        assert counts(df, "0000922621") == {"CommonClassA": 46_189_068.0, "CommonClassB": 2_542.0}
        assert set(df.loc[df["cik"] == "0000922621", "end"]) == {pd.Timestamp("2024-10-25")}

    def test_berkshire_keeps_its_one_class_total_beside_the_classes(self, tmp_path):
        df = dei_class.extract_cover_shares(archive(tmp_path, "2011q2"))
        assert counts(df, "0001067983") == {
            None: 941_481.0,
            "CommonClassA": 941_481.0,
            "CommonClassB": 1_061_009_224.0,
        }
        total = df[df["member"].isna()].iloc[0]
        assert total["axis"] is None
        assert total["segments"] == ""
        assert total["end"] == pd.Timestamp("2011-04-29")
        assert total["filed"] == pd.Timestamp("2011-05-06")

    def test_other_dei_facts_are_not_share_counts(self, tmp_path):
        df = dei_class.extract_cover_shares(archive(tmp_path, "2011q2"))
        assert len(df) == 3  # the archive also holds Berkshire's EntityPublicFloat

    def test_a_fact_with_several_dimensions_keeps_only_its_segments(self, tmp_path):
        both = "ClassOfStock=CommonClassA;LegalEntity=SubsidiaryCo;"
        path = synthetic(
            tmp_path,
            ["EntityCommonStockSharesOutstanding dei/2019 20200229 shares 0xab 2 100.0000 -1.0"],
            {"0xab": both},
        )
        row = dei_class.extract_cover_shares(path).iloc[0]
        assert row["axis"] is None
        assert row["member"] is None
        assert row["segments"] == both
        assert row["end"] == pd.Timestamp("2020-03-01")  # a date after the month end it rounds to

    def test_a_typed_member_keeps_every_character_after_its_axis(self, tmp_path):
        path = synthetic(
            tmp_path,
            ["EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xcd 1 7.0000 0.0"],
            {"0xcd": "ClassOfStock=Units, 1 = 1 Class A;"},
        )
        row = dei_class.extract_cover_shares(path).iloc[0]
        assert (row["axis"], row["member"]) == ("ClassOfStock", "Units, 1 = 1 Class A")

    def test_only_the_dei_tag_in_shares_counts(self, tmp_path):
        path = synthetic(
            tmp_path,
            [
                "EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0x00000000 0 10.0000 0.0",
                "EntityCommonStockSharesOutstanding 0000000042-20-000001 20200131 shares 0x00000000 0 11.0000 0.0",
                "EntityCommonStockSharesOutstanding dei/2019 20200131 pure 0x00000000 0 12.0000 0.0",
            ],
            {},
        )
        assert dei_class.extract_cover_shares(path)["val"].tolist() == [10.0]

    def test_a_nil_count_is_no_count(self, tmp_path):
        path = synthetic(
            tmp_path,
            [
                "EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0x00000000 0 nil 0.0",
                "EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xa 1 5.0000 0.0",
            ],
            {"0xa": "ClassOfStock=CommonClassA;"},
        )
        assert dei_class.extract_cover_shares(path)["val"].tolist() == [5.0]

    def test_a_quoted_value_holding_a_tab_is_one_value(self, tmp_path):
        # 2024_10 dim.tsv line 37114: a quoted InvestmentIdentifier member with a tab inside
        investment = '"InvestmentIdentifier=Debt Investments Healthcare Services\tSenior Secured;"'
        path = synthetic(
            tmp_path,
            ["EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xa 1 5.0000 0.0"],
            {"0xff": investment, "0xa": "ClassOfStock=CommonClassA;"},
        )
        row = dei_class.extract_cover_shares(path).iloc[0]
        assert (row["member"], row["val"]) == ("CommonClassA", 5.0)

    def test_a_quoted_footnote_holding_a_tab_leaves_the_count_whole(self, tmp_path):
        path = synthetic(
            tmp_path,
            ["EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xa 1 5.0000 0.0"],
            {"0xa": "ClassOfStock=CommonClassA;"},
            footnote='"As of the cover date\tper the transfer agent"',
        )
        row = dei_class.extract_cover_shares(path).iloc[0]
        assert (row["member"], row["val"], row["end"]) == ("CommonClassA", 5.0, pd.Timestamp("2020-01-31"))

    def test_a_quoted_member_holding_a_tab_is_unquoted(self, tmp_path):
        path = synthetic(
            tmp_path,
            ["EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xa 1 5.0000 0.0"],
            {"0xa": '"ClassOfStock=Class A\tVoting;"'},
        )
        row = dei_class.extract_cover_shares(path).iloc[0]
        assert (row["axis"], row["member"], row["segments"]) == (
            "ClassOfStock",
            "Class A\tVoting",
            "ClassOfStock=Class A\tVoting;",
        )

    def test_a_footnote_opening_a_quote_it_never_closes_swallows_nothing(self, tmp_path):
        # 2016q2 num.tsv line 4069643: a footnote cut short before its closing quote
        path = synthetic(
            tmp_path,
            [
                "EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xa 1 5.0000 0.0",
                "EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xb 1 7.0000 0.0",
            ],
            {"0xa": "ClassOfStock=CommonClassA;", "0xb": "ClassOfStock=CommonClassB;"},
            footnote='"Pursuant to the IDR Giveback Amendment, IDR payments to',
        )
        assert counts(dei_class.extract_cover_shares(path), "0000000042") == {
            "CommonClassA": 5.0,
            "CommonClassB": 7.0,
        }

    def test_a_count_with_a_stray_tab_fails_loud(self, tmp_path):
        path = synthetic(
            tmp_path,
            ["EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xa 1 5.0000 0.0"],
            {"0xa": "ClassOfStock=CommonClassA;"},
            footnote="unquoted\ttab",
        )
        with pytest.raises(dei_class.DeiClassError, match=r"x_notes\.zip num\.tsv record 2: 17 values"):
            dei_class.extract_cover_shares(path)

    def test_a_stray_tab_in_a_record_not_needed_is_skipped(self, tmp_path):
        path = synthetic(
            tmp_path,
            ["EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xa 1 5.0000 0.0"],
            {"0xff": "InvestmentIdentifier=Debt\tSenior;", "0xa": "ClassOfStock=CommonClassA;"},
        )
        assert dei_class.extract_cover_shares(path)["member"].tolist() == ["CommonClassA"]

    def test_a_changed_layout_fails_loud(self, tmp_path):
        path = tmp_path / "bad_notes.zip"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("num.tsv", "adsh\ttag\n")
            zf.writestr("sub.tsv", "adsh\tcik\n")
            zf.writestr("dim.tsv", "dimhash\tsegments\n")
        with pytest.raises(dei_class.DeiClassError, match=r"num\.tsv layout changed"):
            dei_class.extract_cover_shares(path)


def slice_of(tmp_path: Path, zip_path: Path) -> Path:
    """The cached slice of one archive, as ``download_notes_archives`` leaves it."""
    out = tmp_path / f"dei_{zip_path.stem}.parquet"
    dei_class.extract_cover_shares(zip_path).to_parquet(out, index=False)
    return out


class TestBuildDeiClassShares:
    def test_slices_become_one_series_with_quality_flags(self, tmp_path):
        slices = [slice_of(tmp_path, archive(tmp_path, n)) for n in ("2011q2", "2024_10")]
        df, report = dei_class.build_dei_class_shares(slices)
        assert [*dei_class.COLUMNS, "quality"] == list(df.columns)
        assert len(df) == 8
        assert set(df["quality"]) == {"ok"}
        assert report["archives"] == 2
        assert report["rows"] == 8
        assert report["filings"] == 3
        assert report["ciks"] == 3
        assert report["filed_span"] == ["2011-05-06", "2024-10-31"]
        assert report["rows_by_axis"] == {"ClassOfStock": 7, "none": 1}

    def test_a_filing_in_two_archives_counts_once(self, tmp_path):
        once = archive(tmp_path, "2024_10")
        again = tmp_path / "again"
        again.mkdir()
        slices = [slice_of(tmp_path, once), slice_of(again, once)]
        df, report = dei_class.build_dei_class_shares(slices)
        assert len(df) == 5
        assert report["duplicate_rows_dropped"] == 5

    def test_two_values_for_one_class_in_one_filing_are_kept_and_counted(self, tmp_path):
        path = synthetic(
            tmp_path,
            [
                "EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xa 1 100.0000 0.0",
                "EntityCommonStockSharesOutstanding dei/2019 20200131 shares 0xa 1 120.0000 0.0",
            ],
            {"0xa": "ClassOfStock=CommonClassA;"},
        )
        df, report = dei_class.build_dei_class_shares([slice_of(tmp_path, path)])
        assert sorted(df["val"]) == [100.0, 120.0]
        assert report["conflicting_counts"] == 1

    def test_each_class_is_its_own_series_for_the_quality_flags(self, tmp_path):
        rows = [
            f"EntityCommonStockSharesOutstanding dei/2019 2020{m:02d}28 shares {h} 1 {v} 0.0"
            for m in range(1, 7)
            for h, v in (("0xa", "50000000.0000"), ("0xb", "2500.0000"))
        ]
        rows[-1] = "EntityCommonStockSharesOutstanding dei/2019 20200628 shares 0xb 1 0.0000 0.0"
        dims = {"0xa": "ClassOfStock=CommonClassA;", "0xb": "ClassOfStock=CommonClassB;"}
        df, report = dei_class.build_dei_class_shares([slice_of(tmp_path, synthetic(tmp_path, rows, dims))])
        flags = df.groupby("member")["quality"].apply(lambda q: sorted(set(q))).to_dict()
        assert flags == {"CommonClassA": ["ok"], "CommonClassB": ["nonpositive", "ok"]}
        assert report["quality"] == {"ok": 11, "nonpositive": 1}

    def test_no_slices_fails_loud(self):
        with pytest.raises(dei_class.DeiClassError, match="no FSNDS"):
            dei_class.build_dei_class_shares([])


INDEX_HTML = """
<a href="/files/dera/data/financial-statement-notes-data-sets/2025_10_notes.zip">October 2025</a>
<a href="/files/dera/data/financial-statement-notes-data-sets/2010q1_notes_1.zip">2010 Q1</a>
<a href="/files/dera/data/financial-statement-notes-data-sets/2025q3_notes.zip">2025 Q3</a>
<a href="/files/dera/data/financial-statement-notes-data-sets/2025_10_notes.zip">October 2025</a>
<a href="/files/dera/data/financial-statement-data-sets/2025q3.zip">not a notes archive</a>
"""


class TestListNotesArchives:
    def test_names_come_from_the_index_oldest_first(self):
        assert dei_class.list_notes_archives(INDEX_HTML) == [
            "2010q1_notes_1.zip",
            "2025q3_notes.zip",
            "2025_10_notes.zip",
        ]

    def test_an_index_without_archives_fails_loud(self):
        with pytest.raises(dei_class.DeiClassError, match="no archive"):
            dei_class.list_notes_archives("<html>moved</html>")


class FakeSec:
    """``requests.get`` for the FSNDS index and archives, recording each URL asked for."""

    def __init__(self, archives: dict[str, bytes], status: int = 200):
        self.archives = archives
        self.status = status
        self.urls: list[str] = []

    def __call__(self, url, headers=None, **kwargs):
        assert headers == {"User-Agent": "Test test@example.com"}
        self.urls.append(url)
        sec = self

        class Resp:
            status_code = sec.status
            text = "".join(
                f'<a href="/files/dera/data/financial-statement-notes-data-sets/{n}">x</a>'
                for n in sec.archives
            )

            def iter_content(self, chunk_size=1):
                body = sec.archives[url.rsplit("/", 1)[1]]
                for i in range(0, len(body), 7):
                    yield body[i : i + 7]

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return Resp()


class TestDownloadNotesArchives:
    def test_each_listed_archive_becomes_a_slice_and_its_zip_is_discarded(self, tmp_path, monkeypatch):
        fake = FakeSec({"2011q2_notes.zip": archive(tmp_path, "2011q2").read_bytes()})
        monkeypatch.setattr(dei_class.requests, "get", fake)
        cache = tmp_path / "fsnds"
        paths = dei_class.download_notes_archives(cache, "Test test@example.com")
        assert paths == [cache / "dei_2011q2_notes.parquet"]
        assert counts(pd.read_parquet(paths[0]), "0001067983")["CommonClassB"] == 1_061_009_224.0
        assert sorted(p.name for p in cache.iterdir()) == ["dei_2011q2_notes.parquet"]

    def test_a_cached_slice_is_not_downloaded_again(self, tmp_path, monkeypatch):
        fake = FakeSec({"2011q2_notes.zip": archive(tmp_path, "2011q2").read_bytes()})
        monkeypatch.setattr(dei_class.requests, "get", fake)
        cache = tmp_path / "fsnds"
        dei_class.download_notes_archives(cache, "Test test@example.com", archives=["2011q2_notes.zip"])
        dei_class.download_notes_archives(cache, "Test test@example.com", archives=["2011q2_notes.zip"])
        assert len(fake.urls) == 1
        dei_class.download_notes_archives(
            cache, "Test test@example.com", archives=["2011q2_notes.zip"], force=True
        )
        assert len(fake.urls) == 2

    def test_a_failed_download_fails_loud_and_leaves_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(dei_class.requests, "get", FakeSec({"2011q2_notes.zip": b""}, status=404))
        cache = tmp_path / "fsnds"
        with pytest.raises(dei_class.DeiClassError, match="404"):
            dei_class.download_notes_archives(cache, "Test test@example.com", archives=["2011q2_notes.zip"])
        assert list(cache.iterdir()) == []
