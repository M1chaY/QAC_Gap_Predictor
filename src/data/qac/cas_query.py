"""PubChem卤化盐CAS查询与严格CAS校验。"""

from __future__ import annotations

import re
from typing import Callable

from src.data.qac.pubchem_query import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT,
    PUBCHEM_BASE_URL,
    STATUS_FOUND,
    STATUS_NOT_FOUND,
    query_pubchem_cid,
    request_pubchem_json,
)


CAS_PATTERN = re.compile(r"^\d{2,7}-\d{2}-\d$")


def add_halide_to_smiles(smiles: str, halide: str = "Br") -> str:
    """把季铵阳离子SMILES转换为指定卤化盐SMILES。"""
    halide_map = {"Br": ".[Br-]", "Cl": ".[Cl-]", "I": ".[I-]", "F": ".[F-]"}
    if halide not in halide_map:
        raise ValueError(f"halide must be one of {list(halide_map)}")
    return smiles + halide_map[halide]


def is_valid_cas_number(value: str) -> bool:
    """验证CAS格式和末位校验码，排除EC号等数字同义词。"""
    if not isinstance(value, str) or not CAS_PATTERN.fullmatch(value.strip()):
        return False
    digits = value.replace("-", "")
    checksum = sum(
        int(digit) * weight
        for weight, digit in enumerate(reversed(digits[:-1]), start=1)
    ) % 10
    return checksum == int(digits[-1])


def extract_valid_cas_numbers(synonyms: list[str], limit: int = 3) -> tuple[list[str], list[str]]:
    """从同义词中提取去重后的有效CAS，并返回被丢弃的数字编号。"""
    valid = []
    discarded = []
    for synonym in synonyms:
        if not isinstance(synonym, str) or "-" not in synonym:
            continue
        if is_valid_cas_number(synonym):
            if synonym not in valid:
                valid.append(synonym)
        elif all(part.isdigit() for part in synonym.split("-")):
            discarded.append(synonym)
    return valid[:limit], discarded


def query_cas_numbers(
    smiles: str,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    session=None,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict:
    """查询盐结构同义词，并仅返回通过校验位的CAS号。"""
    cid_kwargs = {
        "timeout": timeout,
        "max_retries": max_retries,
        "session": session,
    }
    if sleep_fn is not None:
        cid_kwargs["sleep_fn"] = sleep_fn
    cid_result = query_pubchem_cid(smiles, **cid_kwargs)
    if cid_result["pubchem_status"] != STATUS_FOUND:
        return {
            "cas_numbers": "",
            "cas_status": cid_result["pubchem_status"],
            "cas_error": cid_result["pubchem_error"],
            "cas_http_status": cid_result["pubchem_http_status"],
            "cas_attempts": cid_result["pubchem_attempts"],
            "discarded_numeric_synonyms": 0,
        }

    url = f"{PUBCHEM_BASE_URL}/compound/cid/{cid_result['cid']}/synonyms/JSON"
    request_kwargs = {
        "timeout": timeout,
        "max_retries": max_retries,
        "session": session,
    }
    if sleep_fn is not None:
        request_kwargs["sleep_fn"] = sleep_fn
    response = request_pubchem_json(url, **request_kwargs)
    if response["status"] != "OK":
        return {
            "cas_numbers": "",
            "cas_status": response["status"],
            "cas_error": response["error"],
            "cas_http_status": response["http_status"],
            "cas_attempts": cid_result["pubchem_attempts"] + response["attempts"],
            "discarded_numeric_synonyms": 0,
        }

    information = response["data"].get("InformationList", {}).get("Information", [])
    synonyms = information[0].get("Synonym", []) if information else []
    valid, discarded = extract_valid_cas_numbers(synonyms)
    return {
        "cas_numbers": ", ".join(valid),
        # 没有CAS是正常的数据库结果，不属于查询错误。
        "cas_status": "FOUND" if valid else STATUS_NOT_FOUND,
        "cas_error": "",
        "cas_http_status": response["http_status"],
        "cas_attempts": cid_result["pubchem_attempts"] + response["attempts"],
        "discarded_numeric_synonyms": len(discarded),
    }


def get_cas_number(
    smiles: str,
    verbose: bool = False,
    salt_type: str = "",
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """兼容旧接口：返回逗号分隔的有效CAS字符串。"""
    result = query_cas_numbers(smiles, timeout=timeout)
    if verbose and salt_type:
        print(f"  {salt_type}: {result['cas_status']} {result['cas_numbers']}")
    return result["cas_numbers"]
