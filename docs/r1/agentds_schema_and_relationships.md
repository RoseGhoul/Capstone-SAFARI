# AgentDS Retail Banking — Schema, Integrity & Relationship Report

- **Repository**: `lainmn/AgentDS-RetailBanking` (https://huggingface.co/datasets/lainmn/AgentDS-RetailBanking)
- **Pinned Commit SHA**: `a709a39c77241ded4583dbcb870ebaaa54a331ae`
- **License**: `cc-by-nc-sa-4.0` — Non-commercial research with attribution (`Luo et al., 2026, arXiv:2603.19005`).
- **Local Storage**: `datasets/external/agentds_retail_banking/` (excluded from Git via `.gitignore`; original files unmodified).

## 1. Downloaded Files & Cryptographic Verification

| Filename | Size (bytes) | SHA-256 | HF LFS Match |
| --- | ---: | --- | --- |
| `.gitattributes` | 2,681 | `0966d19b09c3dcab22629c39f2f5ceb2d12b250ed5783500d79252cae122f564` | N/A (non-LFS) |
| `README.md` | 1,867 | `0beca0d224dbd04edbf74423edc91ba5fe127f4f35c333e5b1ab85a26d849982` | N/A (non-LFS) |
| `RetailBanking/accounts_all.csv` | 105,202 | `70d1aa6e6a2b915b718e4c976b5d4e57c7cc6e099ac0dc206033dff3047ec2b9` | N/A (non-LFS) |
| `RetailBanking/customer_panel_test.csv` | 452,756 | `afa2c54b83f33bcea01d462b8015d1d5c557ff32b4111903c938425b78323014` | N/A (non-LFS) |
| `RetailBanking/customer_panel_train.csv` | 372,106 | `5a8f9d5c775d2480beb4946c2413e2e7614e8f1f152a414f642d5d8a1bd4c172` | N/A (non-LFS) |
| `RetailBanking/customers_all.csv` | 89,765 | `86557e66d8acb19e1bfee1e6715f24c08298604326f97074b399c5fb5fd2d3ba` | N/A (non-LFS) |
| `RetailBanking/description.md` | 4,683 | `b32bf54d7bbc6468e4ce527cc881e747b1660690060ce9948470b5b95a98fd94` | N/A (non-LFS) |
| `RetailBanking/device_sessions_all.json` | 39,256,586 | `e628abe3b5491ac8ff089d32b2613007b1d9573f1e197ef3be03adb9e1dcba6b` | MATCH |
| `RetailBanking/devices_all.csv` | 35,541 | `39f9f0c1705981b69478324b62fbd29f61b6e8f2ef234ca7d9ff8980f6ed793b` | N/A (non-LFS) |
| `RetailBanking/transactions_test.csv` | 18,827,637 | `c43cde338c1362a45bfb79940c8b0113235d40fc49a81594d240e11b6a64dcb8` | MATCH |
| `RetailBanking/transactions_train.csv` | 19,210,371 | `d78add4aaba949aec1eaa812dc32bec4c4642ad45e1d78f9e20df36f3cdcada6` | MATCH |

## 2. Independent Table Schemas

> Each table was loaded and profiled independently because transaction and customer-panel tables have heterogeneous schemas.

### `customers_all.csv` (1,000 rows x 6 columns)

| Column | Dtype | Missing | Missing % | Distinct |
| --- | --- | ---: | ---: | ---: |
| `CustomerID` | `str` | 0 | 0.00% | 1,000 |
| `Age` | `float64` | 0 | 0.00% | 1,000 |
| `Tenure` | `float64` | 0 | 0.00% | 1,000 |
| `CreditScore` | `float64` | 0 | 0.00% | 1,000 |
| `HomeCity` | `str` | 0 | 0.00% | 197 |
| `AnnualSalary` | `float64` | 0 | 0.00% | 1,000 |

### `accounts_all.csv` (1,643 rows x 6 columns)

| Column | Dtype | Missing | Missing % | Distinct |
| --- | --- | ---: | ---: | ---: |
| `CustomerID` | `str` | 0 | 0.00% | 1,000 |
| `AccountID` | `str` | 0 | 0.00% | 1,643 |
| `Type` | `str` | 0 | 0.00% | 3 |
| `Balance` | `float64` | 0 | 0.00% | 1,643 |
| `Limit` | `float64` | 1,158 | 70.48% | 468 |
| `OpenDate` | `str` | 0 | 0.00% | 1,170 |

### `devices_all.csv` (2,215 rows x 2 columns)

| Column | Dtype | Missing | Missing % | Distinct |
| --- | --- | ---: | ---: | ---: |
| `CustomerID` | `str` | 0 | 0.00% | 1,000 |
| `DeviceID` | `str` | 0 | 0.00% | 2,212 |

### `device_sessions_all.json` (108,883 rows x 7 columns)

| Column | Dtype | Missing | Missing % | Distinct |
| --- | --- | ---: | ---: | ---: |
| `CustomerID` | `str` | 0 | 0.00% | 1,000 |
| `SessionID` | `str` | 0 | 0.00% | 108,883 |
| `Timestamp` | `str` | 0 | 0.00% | 108,528 |
| `City` | `str` | 0 | 0.00% | 200 |
| `IP` | `str` | 0 | 0.00% | 106,773 |
| `DeviceID` | `str` | 0 | 0.00% | 2,212 |
| `Actions` | `list[str]` | 0 | 0.00% | 39,070 |

### `transactions_train.csv` (152,315 rows x 12 columns)

| Column | Dtype | Missing | Missing % | Distinct |
| --- | --- | ---: | ---: | ---: |
| `Timestamp_dt` | `str` | 0 | 0.00% | 111,310 |
| `TxnID` | `str` | 0 | 0.00% | 152,315 |
| `Timestamp` | `str` | 0 | 0.00% | 116,405 |
| `SessionID` | `str` | 132,858 | 87.23% | 12,251 |
| `CustomerID` | `str` | 0 | 0.00% | 500 |
| `SrcAccount` | `str` | 0 | 0.00% | 828 |
| `DstAccount` | `str` | 145,037 | 95.22% | 1,626 |
| `Channel` | `str` | 0 | 0.00% | 3 |
| `MCC_Group` | `str` | 0 | 0.00% | 6 |
| `Amount` | `float64` | 0 | 0.00% | 152,314 |
| `DeviceID` | `str` | 132,858 | 87.23% | 1,094 |
| `FraudLabel` | `int64` | 0 | 0.00% | 2 |

### `transactions_test.csv` (151,587 rows x 11 columns)

| Column | Dtype | Missing | Missing % | Distinct |
| --- | --- | ---: | ---: | ---: |
| `Timestamp_dt` | `str` | 0 | 0.00% | 110,655 |
| `TxnID` | `str` | 0 | 0.00% | 151,587 |
| `Timestamp` | `str` | 0 | 0.00% | 115,582 |
| `SessionID` | `str` | 131,978 | 87.06% | 12,162 |
| `CustomerID` | `str` | 0 | 0.00% | 500 |
| `SrcAccount` | `str` | 0 | 0.00% | 815 |
| `DstAccount` | `str` | 144,388 | 95.25% | 1,625 |
| `Channel` | `str` | 0 | 0.00% | 3 |
| `MCC_Group` | `str` | 0 | 0.00% | 6 |
| `Amount` | `float64` | 0 | 0.00% | 151,587 |
| `DeviceID` | `str` | 131,978 | 87.06% | 1,116 |

### `customer_panel_train.csv` (13,301 rows x 6 columns)

| Column | Dtype | Missing | Missing % | Distinct |
| --- | --- | ---: | ---: | ---: |
| `CustomerID` | `str` | 0 | 0.00% | 500 |
| `Week` | `int64` | 0 | 0.00% | 27 |
| `Utilisation` | `float64` | 0 | 0.00% | 5,575 |
| `PaymentRatio` | `float64` | 0 | 0.00% | 2,752 |
| `HardInquiries` | `int64` | 0 | 0.00% | 4 |
| `DefaultLabel` | `int64` | 0 | 0.00% | 2 |

### `customer_panel_test.csv` (13,290 rows x 5 columns)

| Column | Dtype | Missing | Missing % | Distinct |
| --- | --- | ---: | ---: | ---: |
| `CustomerID` | `str` | 0 | 0.00% | 500 |
| `Week` | `int64` | 0 | 0.00% | 27 |
| `Utilisation` | `float64` | 0 | 0.00% | 5,279 |
| `PaymentRatio` | `float64` | 0 | 0.00% | 5,277 |
| `HardInquiries` | `int64` | 0 | 0.00% | 4 |

## 3. Entity Counts & Join-Key Relationships

- Unique customers (`customers_all.csv`): **1,000**
- Unique accounts (`accounts_all.csv`): **1,643** — Types: `{'checking': 633, 'savings': 525, 'credit_card': 485}`
- Unique devices (`devices_all.csv`): **2,212**
- Unique sessions (`device_sessions_all.json`): **108,883**
- Accounts -> Customers join: 1,000 unique customers matched.
- Devices -> Customers join: 1,000 unique customers matched.
- Sessions -> Customers join: 1,000 unique customers matched; Devices matched: 2,173/2,212.

### Transaction Foreign-Key Integrity

| Metric | `transactions_train.csv` | `transactions_test.csv` |
| --- | ---: | ---: |
| Rows | 152,315 | 151,587 |
| Unique Customers | 500 | 500 |
| `CustomerID` in `customers_all` | 152,315 | 151,587 |
| `SrcAccount` non-null / in `accounts_all` | 152,315 / 152,315 | 151,587 / 151,587 |
| `SrcAccount` owned by `CustomerID` | 152,315 | 151,587 |
| `DstAccount` non-null / in `accounts_all` | 7,278 / 7,278 | 7,199 / 7,199 |
| `DstAccount` external/merchant (not in `accounts_all`) | 0 | 0 |
| `DstAccount` belonging to another bank customer | 7,272 | 7,191 |
| `SessionID` non-null / in `device_sessions_all` | 19,457 / 19,457 | 19,609 / 19,609 |
| Timestamp Range | `2025-01-01 00:00:00` to `2025-06-30 23:55:00` | `2025-01-01 00:00:00` to `2025-06-30 23:59:00` |

### Train/Test & Cross-Task Customer Overlaps

- `transactions_train` vs `transactions_test` shared customers: **0** (train=500, test=500)
- `customer_panel_train` vs `customer_panel_test` shared customers: **0** (train=500, test=500)
- `transactions_train` AND `customer_panel_train` shared customers: **500**
- `transactions_test` AND `customer_panel_test` shared customers: **500**
- `transactions_train` AND `customer_panel_test` shared customers: **0**
- `transactions_test` AND `customer_panel_train` shared customers: **0**

## 4. Target Labels & Critical Semantic Distinctions

- `transactions_train.FraudLabel`: `{'0': 151808, '1': 507}` (positive rate = **0.333%**; absent from `transactions_test.csv`).
- `customer_panel_train.DefaultLabel`: `{'0': 12073, '1': 1228}` (positive rate = **9.232%**, covering **107** unique customers; absent from `customer_panel_test.csv`).
- **APP Semantic Distinction**: AgentDS `FraudLabel` represents general retail-banking transaction fraud across channels (`online`, `ATM`, `branch`) and merchant categories (`MCC_Group`). It is **NOT** identical to Authorized Push Payment (APP) social-engineering scam fraud (`APP_B_v1`), which relies on UK-style push-transfer behavioral signals (Confirmation of Payee, phone/SMS social-engineering alerts, PaySim transfer types, balance depletion ratios).
- **NPA Semantic Distinction**: AgentDS `DefaultLabel` represents a customer-week credit-card/revolving-credit default event over a 26-week synthetic retail-banking panel (`Utilisation`, `PaymentRatio`, `HardInquiries`). It is **NOT** identical to Home Credit loan-application NPA default (`NPA_REF_LGBM_50`), which models installment-loan origination risk using external bureau scores (`EXT_SOURCE_2/3`), loan/annuity/goods amounts, and extensive credit-bureau histories.
- **Temporal & Static-Snapshot Leakage Warning**: `accounts_all.csv` provides a single `Balance` column per account with no historical balance-snapshot timestamp. Using `accounts_all.Balance` as a pre-transaction balance for historical transactions risks **temporal lookahead leakage** (it reflects the end-of-period or static snapshot balance rather than point-in-time balance before each transaction).
