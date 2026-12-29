"""Strict, opt-in typed reads. No prompt recognition, model access or shared state."""

from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.evidence import integer_record

router = APIRouter()
JobId = Annotated[str, Field(pattern=r"^[0-9]{1,16}$")]


class Lookup(BaseModel):
    """Each line contains job ID, stock and reserved units, separated by |."""

    model_config = ConfigDict(extra="forbid", strict=True)
    key: JobId
    rows: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(min_length=1, max_length=128)


class Inventory(BaseModel):
    stock: int
    reserved: int


@router.post("/v1/lookup/inventory")
async def lookup_inventory(request: Lookup) -> Inventory:
    """Select the requested record only after validating the entire caller-supplied table."""
    try:
        for line in request.rows:
            key, stock, reserved = (v.strip(" \t") for v in line.split("|"))
            if any(not (s.isascii() and s.isdecimal() and len(s) <= 16) for s in (key, stock, reserved)):
                raise ValueError
            if not int(reserved) <= int(stock) <= 2**53 - 1:
                raise ValueError
        a, b = integer_record(request.rows, request.key, 2, max_rows=128)
    except ValueError:
        raise HTTPException(422, "A unique job and a valid inventory table are required") from None
    return Inventory(stock=a, reserved=b)
