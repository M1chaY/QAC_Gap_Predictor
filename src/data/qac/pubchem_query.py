"""PubChem PUG REST 查询工具。

网络错误与“数据库中不存在”必须严格区分。所有底层查询都返回结构化状态，
调用方可以安全地重试和断点续查，避免把临时超时清洗成负样本。
"""

from __future__ import annotations

import time
import urllib.parse
from datetime import datetime, timezone
from typing import Callable, Optional

import requests
from rdkit import Chem


PUBCHEM_AVAILABLE = True  # 当前实现直接使用 REST API，不依赖 pubchempy。
DEFAULT_TIMEOUT = 30
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_SECONDS = 1.0
PUBCHEM_BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}

STATUS_FOUND = "FOUND"
STATUS_NOT_FOUND = "NOT_FOUND"
STATUS_INVALID_INPUT = "INVALID_INPUT"
STATUS_QUERY_ERROR = "QUERY_ERROR"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def request_pubchem_json(
    url: str,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    session=None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict:
    """请求PubChem JSON，并返回可区分的成功/不存在/错误状态。"""
    client = session or requests
    last_error = ""
    last_http_status: Optional[int] = None
    last_attempt = 0

    for attempt in range(1, max_retries + 1):
        last_attempt = attempt
        try:
            response = client.get(url, timeout=timeout)
            last_http_status = int(response.status_code)

            if response.status_code == 200:
                try:
                    return {
                        "status": "OK",
                        "data": response.json(),
                        "error": "",
                        "http_status": 200,
                        "attempts": attempt,
                    }
                except ValueError as error:
                    last_error = f"Invalid JSON response: {error}"
            elif response.status_code == 404:
                return {
                    "status": STATUS_NOT_FOUND,
                    "data": None,
                    "error": "",
                    "http_status": 404,
                    "attempts": attempt,
                }
            else:
                last_error = f"HTTP {response.status_code}"

            if response.status_code not in RETRYABLE_HTTP_CODES:
                break

            retry_after = response.headers.get("Retry-After")
            delay = (
                float(retry_after)
                if retry_after and retry_after.replace(".", "", 1).isdigit()
                else backoff_seconds * (2 ** (attempt - 1))
            )
            if attempt < max_retries:
                sleep_fn(delay)

        except requests.exceptions.Timeout as error:
            last_error = f"Timeout: {error}"
            if attempt < max_retries:
                sleep_fn(backoff_seconds * (2 ** (attempt - 1)))
        except requests.exceptions.RequestException as error:
            last_error = f"Request error: {error}"
            if attempt < max_retries:
                sleep_fn(backoff_seconds * (2 ** (attempt - 1)))
        except Exception as error:  # 保留错误信息，不能伪装成NOT_FOUND。
            last_error = f"Unexpected error: {error}"
            break

    return {
        "status": STATUS_QUERY_ERROR,
        "data": None,
        "error": last_error or "Unknown PubChem query error",
        "http_status": last_http_status,
        "attempts": last_attempt,
    }


def query_pubchem_cid(
    smiles: str,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    session=None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict:
    """按SMILES查询CID；CID=0被明确解释为NOT_FOUND。"""
    if not isinstance(smiles, str) or not smiles.strip():
        return {
            "cid": None,
            "pubchem_status": STATUS_INVALID_INPUT,
            "pubchem_error": "SMILES is empty",
            "pubchem_http_status": None,
            "pubchem_attempts": 0,
            "pubchem_checked_at": _now_iso(),
        }
    if Chem.MolFromSmiles(smiles) is None:
        return {
            "cid": None,
            "pubchem_status": STATUS_INVALID_INPUT,
            "pubchem_error": "RDKit cannot parse SMILES",
            "pubchem_http_status": None,
            "pubchem_attempts": 0,
            "pubchem_checked_at": _now_iso(),
        }

    encoded_smiles = urllib.parse.quote(smiles, safe="")
    url = f"{PUBCHEM_BASE_URL}/compound/smiles/{encoded_smiles}/cids/JSON"
    response = request_pubchem_json(
        url,
        timeout=timeout,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
        session=session,
        sleep_fn=sleep_fn,
    )

    result = {
        "cid": None,
        "pubchem_status": response["status"],
        "pubchem_error": response["error"],
        "pubchem_http_status": response["http_status"],
        "pubchem_attempts": response["attempts"],
        "pubchem_checked_at": _now_iso(),
    }
    if response["status"] != "OK":
        return result

    cids = response["data"].get("IdentifierList", {}).get("CID", [])
    positive_cids = [int(cid) for cid in cids if int(cid) > 0]
    if not positive_cids:
        result["pubchem_status"] = STATUS_NOT_FOUND
        return result

    result["cid"] = positive_cids[0]
    result["pubchem_status"] = STATUS_FOUND
    return result


PROPERTY_COLUMNS = {
    "IUPACName": "iupac_name",
    "MolecularWeight": "molecular_weight",
    "MolecularFormula": "molecular_formula",
    "Complexity": "complexity",
    "RotatableBondCount": "rotatable_bond_count",
    "HeavyAtomCount": "heavy_atom_count",
    "XLogP": "xlogp",
}


def fetch_pubchem_properties_by_cid(
    cid: int,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    session=None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict:
    """直接按已验证CID获取属性，避免再次通过SMILES解析CID。"""
    empty_properties = {column: None for column in PROPERTY_COLUMNS.values()}
    try:
        cid = int(cid)
    except (TypeError, ValueError):
        return {
            **empty_properties,
            "property_status": STATUS_INVALID_INPUT,
            "property_error": f"Invalid CID: {cid}",
            "property_http_status": None,
            "property_attempts": 0,
            "property_checked_at": _now_iso(),
        }
    if cid <= 0:
        return {
            **empty_properties,
            "property_status": STATUS_INVALID_INPUT,
            "property_error": f"CID must be positive: {cid}",
            "property_http_status": None,
            "property_attempts": 0,
            "property_checked_at": _now_iso(),
        }

    props = ",".join(PROPERTY_COLUMNS)
    url = f"{PUBCHEM_BASE_URL}/compound/cid/{cid}/property/{props}/JSON"
    response = request_pubchem_json(
        url,
        timeout=timeout,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
        session=session,
        sleep_fn=sleep_fn,
    )
    result = {
        **empty_properties,
        "property_status": response["status"],
        "property_error": response["error"],
        "property_http_status": response["http_status"],
        "property_attempts": response["attempts"],
        "property_checked_at": _now_iso(),
    }
    if response["status"] != "OK":
        return result

    properties = response["data"].get("PropertyTable", {}).get("Properties", [])
    if not properties:
        result["property_status"] = STATUS_QUERY_ERROR
        result["property_error"] = "PubChem response contains no property row"
        return result

    row = properties[0]
    for source_name, output_name in PROPERTY_COLUMNS.items():
        result[output_name] = row.get(source_name)
    result["property_status"] = "COMPLETE"
    return result


def validate_pubchem_compound(
    smiles: str,
    verbose: bool = False,
    idx: int = None,
    total: int = None,
    get_properties: bool = False,
    timeout: int = DEFAULT_TIMEOUT,
) -> Optional[dict]:
    """兼容旧调用：仅FOUND时返回信息，否则返回None。"""
    prefix = f"[{idx}/{total}] " if idx is not None and total is not None else ""
    cid_result = query_pubchem_cid(smiles, timeout=timeout)
    if cid_result["pubchem_status"] != STATUS_FOUND:
        if verbose:
            print(f"{prefix}{cid_result['pubchem_status']}: {smiles}")
        return None

    info = {"cid": cid_result["cid"]}
    if get_properties:
        properties = fetch_pubchem_properties_by_cid(
            cid_result["cid"], timeout=timeout
        )
        info.update(
            {
                key: value
                for key, value in properties.items()
                if key in PROPERTY_COLUMNS.values()
            }
        )
    if verbose:
        print(f"{prefix}Found: CID={info['cid']}")
    return info
