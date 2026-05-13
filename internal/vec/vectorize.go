// Package vec faz a conversão de payload JSON em vetor [14]float32.
//
// Mesmas regras do Python (docs/en/DETECTION_RULES.md do desafio):
// 14 dimensões normalizadas em [0, 1] com sentinela -1 nas posições 5/6
// quando last_transaction for null.
package vec

import (
	"time"
)

const Dim = 14

// Constantes de normalização (resources/normalization.json).
const (
	maxAmount             = 10_000.0
	maxInstallments       = 12.0
	amountVsAvgRatio      = 10.0
	maxMinutes            = 1440.0
	maxKM                 = 1000.0
	maxTxCount24h         = 20.0
	maxMerchantAvgAmount  = 10_000.0
	mccDefault            = 0.5
)

// MCC risk lookup (resources/mcc_risk.json). Tabela pequena, map é OK.
// Em hot path poderia ser uma busca string-int via switch — micro-otim
// adiada até medirmos gargalo.
var mccRisk = map[string]float32{
	"5411": 0.15, "5812": 0.30, "5912": 0.20, "5944": 0.45,
	"7801": 0.80, "7802": 0.75, "7995": 0.85, "4511": 0.35,
	"5311": 0.25, "5999": 0.50,
}

// Payload corresponde ao JSON da Rinha. Campos não usados são omitidos
// (encoding/json ignora extras silenciosamente).
type Payload struct {
	ID          string `json:"id"`
	Transaction struct {
		Amount       float32 `json:"amount"`
		Installments float32 `json:"installments"`
		RequestedAt  string  `json:"requested_at"`
	} `json:"transaction"`
	Customer struct {
		AvgAmount      float32  `json:"avg_amount"`
		TxCount24h     float32  `json:"tx_count_24h"`
		KnownMerchants []string `json:"known_merchants"`
	} `json:"customer"`
	Merchant struct {
		ID        string  `json:"id"`
		MCC       string  `json:"mcc"`
		AvgAmount float32 `json:"avg_amount"`
	} `json:"merchant"`
	Terminal struct {
		IsOnline    bool    `json:"is_online"`
		CardPresent bool    `json:"card_present"`
		KmFromHome  float32 `json:"km_from_home"`
	} `json:"terminal"`
	LastTransaction *struct {
		Timestamp      string  `json:"timestamp"`
		KmFromCurrent  float32 `json:"km_from_current"`
	} `json:"last_transaction"`
}

func clamp(x float32) float32 {
	if x < 0 {
		return 0
	}
	if x > 1 {
		return 1
	}
	return x
}

// Vectorize converte um Payload em [14]float32. Sem alocação no heap:
// retorna array (não slice), passado por valor — compilador aloca no
// stack do caller.
func Vectorize(p *Payload) [Dim]float32 {
	requested, _ := time.Parse(time.RFC3339, p.Transaction.RequestedAt)

	var v [Dim]float32

	v[0] = clamp(p.Transaction.Amount / maxAmount)
	v[1] = clamp(p.Transaction.Installments / maxInstallments)
	v[2] = clamp((p.Transaction.Amount / p.Customer.AvgAmount) / amountVsAvgRatio)
	v[3] = float32(requested.Hour()) / 23.0
	// Weekday Go: Sunday=0, Monday=1, ..., Saturday=6
	// Rinha quer: Mon=0, ..., Sun=6
	dow := int(requested.Weekday())
	dow = (dow + 6) % 7
	v[4] = float32(dow) / 6.0

	if p.LastTransaction == nil {
		v[5] = -1
		v[6] = -1
	} else {
		last, _ := time.Parse(time.RFC3339, p.LastTransaction.Timestamp)
		minutes := requested.Sub(last).Minutes()
		v[5] = clamp(float32(minutes) / maxMinutes)
		v[6] = clamp(p.LastTransaction.KmFromCurrent / maxKM)
	}

	v[7] = clamp(p.Terminal.KmFromHome / maxKM)
	v[8] = clamp(p.Customer.TxCount24h / maxTxCount24h)
	if p.Terminal.IsOnline {
		v[9] = 1
	}
	if p.Terminal.CardPresent {
		v[10] = 1
	}
	// Inversão: 1 = merchant DESCONHECIDO
	known := false
	for _, m := range p.Customer.KnownMerchants {
		if m == p.Merchant.ID {
			known = true
			break
		}
	}
	if !known {
		v[11] = 1
	}
	risk, ok := mccRisk[p.Merchant.MCC]
	if !ok {
		risk = mccDefault
	}
	v[12] = risk
	v[13] = clamp(p.Merchant.AvgAmount / maxMerchantAvgAmount)
	return v
}
