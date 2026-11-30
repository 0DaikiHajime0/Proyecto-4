"""Esquemas de entrada del endpoint /predict documentados en el README."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class TransactionRequest(BaseModel):
    type: TransactionType = Field(..., description="Tipo de transacción PaySim.")

    @field_validator("type", mode="before")
    @classmethod
    def normalize_type(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper().replace("-", "_")
        return value
    amount: float = Field(..., ge=0, description="Importe de la transacción.")
    nameOrig: str = Field(..., min_length=1, description="Identificador de la cuenta de origen.")
    oldbalanceOrg: float = Field(..., ge=0, description="Saldo origen antes de la transacción.")
    newbalanceOrig: float = Field(..., ge=0, description="Saldo origen después de la transacción.")
    nameDest: str = Field(..., min_length=1, description="Identificador de la cuenta destino.")
    oldbalanceDest: float = Field(..., ge=0, description="Saldo destino antes de la transacción.")
    newbalanceDest: float = Field(..., ge=0, description="Saldo destino después de la transacción.")
    step: Optional[int] = Field(None, ge=1, le=744, description="Hora de la simulación (1-744).")
    isFlaggedFraud: Optional[int] = Field(0, ge=0, le=1, description="Marca de reglas de negocio.")


class BatchRequest(BaseModel):
    transactions: List[TransactionRequest] = Field(..., min_length=1)
