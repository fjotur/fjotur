import pathlib

from fjotur.job.spec import format_text

DOC = pathlib.Path(__file__).resolve().parents[1] / "docs" / "job-contract.zh-TW.md"  # the format callers are given is the Chinese text


def test_the_format_a_caller_is_given_is_the_contract_as_documented():
    doc = DOC.read_text(encoding="utf-8")
    assert format_text() == doc[doc.index("## 一份工作"):doc.index("## 入口")].rstrip() + "\n"
    assert "`command` 的欄位" in format_text() and "## 拿回的紀錄" in format_text()


def test_both_mcp_servers_give_the_format():
    from fjotur import mcp
    from fjotur.job import mcp as job_mcp

    assert "job_format" in {tool["name"] for tool in mcp.TOOLS}
    assert job_mcp.call(None, "someone", "job_format", {}) == {"format": format_text()}
