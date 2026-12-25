# Decision Intelligence for Factory-to-Product Allocation: Predictive Lead-Time Modeling, Route Clustering, and Counterfactual Simulation at Nassau Candy Distributor

**Prepared for:** Nassau Candy Distributor Leadership & Supply Chain Strategy  
**Dataset:** Nassau Candy Distributor Order & Logistics Records (`10,194` raw records; `10,192` clean records)  

---

## Abstract

Nassau Candy Distributor historically assigns products to five North American manufacturing facilities using static legacy rules. This configuration produces long cross-continental shipping distances (averaging `1,990.86 km` per order), elevated lead times in underserved corridors, and logistics-driven margin risk. This paper develops an end-to-end decision intelligence framework combining geospatial Haversine distance engineering, supervised lead-time prediction (`Linear Regression`, `Random Forest Regressor`, and `Gradient Boosting Regressor`), unsupervised K-Means route clustering, and counterfactual factory-reassignment simulation. A critical data audit uncovers a synthetic multi-year ship-date offset embedded in the historical order logs (`904–1,635` days by `Order ID` cohort) and shows that historical lead time is strongly governed by `Ship Mode` (`Gradient Boosting Regressor` achieves `Test RMSE = 0.9849` days, `Test MAE = 0.7920` days, `Test R² = 0.6847`), with near-zero raw distance correlation (`r = 0.00251`). Coupling the ML baseline with a physical linehaul transit-time and freight-cost sensitivity model enables realistic counterfactual evaluation across all 15 products and 5 factories. Under a balanced priority setting (`60%` speed / `40%` profit), simulated factory reassignments achieve a **16.89% weighted lead-time reduction**, **25.23% average shipping-distance reduction**, **+$1,705.72 net gross profit gain**, **99.81 / 100 Profit Impact Stability**, **85.38 / 100 Scenario Confidence**, and **80.0% SKU coverage (96.96% of order volume)**. We also identify critical capacity-concentration and thin-margin risks (`Kazookles` at `7.69%` gross margin) and recommend a phased, regionally split rollout.

---

## 1. Introduction & Problem Context

Nassau Candy Distributor fulfills orders across **59 U.S. states/territories and Canadian provinces** spanning four macro-regions (`Pacific`, `Atlantic`, `Interior`, `Gulf`) from five manufacturing facilities:

| Legacy Factory | State (Region) | Latitude | Longitude | Assigned Product Lines |
| :--- | :--- | :---: | :---: | :--- |
| **Lot's O' Nuts** | Arizona (`Pacific`) | `32.881893` | `-111.768036` | *Wonka Bar - Nutty Crunch Surprise, Fudge Mallows, Scrumdiddlyumptious* |
| **Wicked Choccy's** | Georgia (`Gulf`) | `32.076176` | `-81.088371` | *Wonka Bar - Milk Chocolate, Triple Dazzle Caramel* |
| **Sugar Shack** | Minnesota (`Interior`) | `48.119140` | `-96.181150` | *Laffy Taffy, SweeTARTS, Nerds, Fun Dip, Fizzy Lifting Drinks* |
| **Secret Factory** | Illinois (`Interior`) | `41.446333` | `-90.565487` | *Everlasting Gobstopper, Lickable Wallpaper, Wonka Gum* |
| **The Other Factory** | Tennessee (`Gulf`) | `35.117500` | `-89.971107` | *Hair Toffee, Kazookles* |

Because each product is locked to a single origin factory regardless of customer location, high-volume Chocolate products produced in southern border hubs (**Lot's O' Nuts** in Arizona and **Wicked Choccy's** in Georgia) routinely traverse `2,700–3,430 km` to reach East Coast or West Coast customers. Leadership lacks a quantitative engine to test alternative factory assignments, estimate operational and financial impact before execution, and rank scalable recommendations.

---

## 2. Data Audit & Preprocessing Methodology

### 2.1 Synthetic Ship-Date Offset Discovery & Normalization
Initial inspection of the `10,194` rows (`0` missing values, `0` duplicate `Row ID`s) revealed an anomalous raw gap between `Order Date` (`2024-01-02` to `2025-12-31`, `DD-MM-YYYY`) and `Ship Date` (`2026-06-30` to `2030-06-28`), yielding raw differences of `904` to `1,642` days. Auditing `Order ID` prefixes (`US-YYYY-...` / `CA-YYYY-...`) against `Same Day` shipments confirmed a deterministic multi-year date-shift artifact introduced during dataset generation:

| Order ID Cohort | Mode `Same Day` Offset (Days) | Recovered `Lead_Time_Days` Range |
| :---: | :---: | :---: |
| `2021` | `904` | `0 – 11` (excl. 2 outliers -> `0 – 8`) |
| `2022` | `1,269` | `0 – 8` |
| `2023` | `1,269` | `0 – 7` |
| `2024` | `1,635` | `0 – 7` |

Subtracting the cohort-specific `Same Day` modal offset and clamping at `0` recovers true operational shipping lead times (`0` to `8` days across `99.98%` of rows, `mean = 3.96` days, `median = 4.0` days).

### 2.2 Outlier Filtering & Feature Matrix Construction
Applying a `2.5 × IQR` rule on `Lead_Time_Days` (`upper bound = 10.0` days) removed **`2` extreme outlier records** (`Lead_Time_Days = 11`), preserving **`10,192` clean order rows** across all **15 products** without truncating high-ticket items such as *Lickable Wallpaper* (`$83.62` mean order sales).

For each order, we mapped destination `State/Province` centroids (`59` U.S. states/DC and Canadian provinces) and computed great-circle **Haversine Distance** (`Distance_km`) from the origin factory, spatial coordinate deltas (`Delta_Lat`, `Delta_Lon`), and unit economics (`Unit_Price`, `Unit_Cost`, `Unit_Profit`, `Profit_Margin`). Continuous features were standardized via `StandardScaler`, and categorical variables (`Product Name`, `Origin_Factory`, `Region`, `Ship Mode`) were one-hot encoded inside a leakage-free `ColumnTransformer`.

---

## 3. Exploratory Data Analysis (EDA)

Across the `10,192` clean order lines (`8,548` unique orders, `5,043` customers, `38,638` units), Nassau Candy generated **`$141,726.03` in total sales**, **`$48,323.23` in manufacturing cost**, and **`$93,402.80` in gross profit** (`65.90%` overall gross margin).

### 3.1 Shipping Mode & Regional Breakdown
Lead time is overwhelmingly stratified by `Ship Mode`:
- **Same Day** (`547` orders): `0.046` days mean (`std = 0.209`)
- **First Class** (`1,548` orders): `2.176` days mean (`std = 0.789`)
- **Second Class** (`1,979` orders): `3.235` days mean (`std = 1.212`)
- **Standard Class** (`6,118` orders, `60.0%` of volume): `4.995` days mean (`std = 1.039`)

Regionally, **Atlantic** orders endure the longest average haul (**`2,349.57 km`** across `2,984` orders), followed by **Pacific** (**`2,035.74 km`**, `3,253` orders), **Gulf** (**`1,765.53 km`**, `1,620` orders), and **Interior** (**`1,626.26 km`**, `2,335` orders).

![Lead Time by Ship Mode and Region](../outputs/figures/fig1_lead_time_and_ship_mode.png)

### 3.2 Factory & Product Concentration
Order volume and profitability are heavily concentrated in the **Chocolate** division (`9,842` orders / `96.57%` of all orders), split between two peripheral factories:
- **Lot's O' Nuts (AZ):** `5,690` orders (`55.8%`), `$76,282.55` sales, `69.13%` margin, **`2,092.69 km` average shipping distance** (highest in the network).
- **Wicked Choccy's (GA):** `4,152` orders (`40.7%`), `$55,352.75` sales, `65.13%` margin, **`1,893.61 km` average shipping distance**.
- **Secret Factory (IL):** `217` orders (`2.1%`), `$8,587.50` sales, `50.59%` margin, **`1,392.60 km` average shipping distance** (lowest distance and lowest mean lead time at `3.71` days).
- **The Other Factory (TN):** `100` orders (`1.0%`), `$1,282.25` sales, **`11.87%` margin** (dragged down by *Kazookles* at **`7.69%` gross margin** on `96` orders), `1,615.83 km` mean distance.
- **Sugar Shack (MN):** `33` orders (`0.3%`), `$220.98` sales, `54.86%` margin, **`4.30` days mean lead time** (slowest factory overall).

![Factory Distance and Gross Margin](../outputs/figures/fig2_factory_distance_and_margin.png)

---

## 4. Predictive Modeling & Evaluation

Using an 80/20 train-test split (`n_train = 8,153`, `n_test = 2,039`) and 5-fold cross-validation (`random_state = 42`), three regressors were trained on `Product Name`, `Origin_Factory`, `Region`, `Ship Mode`, `Distance_km`, factory/destination coordinates, `Units`, and `Sales`:

| Model | Train RMSE | Test RMSE | Test MAE | Test R² | 5-Fold CV RMSE (Mean ± Std) | 5-Fold CV R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | `0.9807` | **`0.9849`** | `0.7920` | **`0.6847`** | **`1.0067 ± 0.0177`** | **`0.6707`** |
| **Random Forest Regressor** | `0.9561` | `0.9860` | **`0.7906`** | `0.6840` | `1.0074 ± 0.0177` | `0.6702` |
| **Linear Regression (Baseline)** | `1.0164` | `1.0006` | `0.7979` | `0.6746` | `1.0155 ± 0.0171` | `0.6649` |

**Model Selection & Interpretability:** **Gradient Boosting Regressor** achieved the lowest `Test RMSE` (`0.9849` days), highest `Test R²` (`0.6847`), and best 5-fold CV generalization (`RMSE = 1.0067`). Feature importance analysis confirms that `Ship Mode` accounts for over `96.6%` of explained split variance (`Standard Class = 0.7579`, `Same Day = 0.1606`, `First Class = 0.0264`, `Second Class = 0.0215`), while spatial features (`Dest_Lat`, `Dest_Lon`, `Delta_Lat`, `Delta_Lon`, `Distance_km`) and `Sales` account for the remaining `~3.4%`.

![Model Comparison and Feature Drivers](../outputs/figures/fig3_model_comparison.png)

Crucially, because historical lead time in the dataset exhibits near-zero raw correlation with Haversine distance (`r = 0.00251`), pure black-box ML substitution alone understates physical transit gains when swapping factories. To resolve this, our simulation engine pairs the Gradient Boosting baseline prediction with a physical linehaul distance-elasticity adjustment.

---

## 5. Route & Product Clustering

K-Means clustering on standardized `(Origin_Factory, Region, Product Name)` route metrics (`Mean_Lead_Time`, `Std_Lead_Time`, `Mean_Distance_km`, `Slow_Order_Rate`, `Orders`, `Profit_Margin`) selected **`k = 6`** (`silhouette = 0.4480`):

| Cluster Label | Routes | Total Orders | Mean Lead Time (d) | Mean Distance (km) | Slow Order Rate (≥5d) | Mean Margin |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Consistently Slow & Long-Haul** | `6` | `11` | **`5.45`** | `2,019.2` | **`96.7%`** | `58.2%` |
| **Congested / High-Friction** | `8` | **`3,898`** | `3.93` | **`3,091.6`** | `39.0%` | `68.1%` |
| **Moderate Regional Balanced** | `12` | `5,944` | `4.00` | `1,228.2` | `41.2%` | `67.1%` |
| **Fast / Margin-Efficient Core** | `14` | `234` | `3.87` | `1,464.3` | `36.9%` | `54.4%` |
| **Margin-Vulnerable Routes** | `4` | `96` | `3.73` | `1,419.0` | `30.0%` | **`7.69%`** |
| **Fast / Low-Delay Express** | `9` | `9` | `2.56` | `1,462.7` | `0.0%` | `63.0%` |

**Key Bottlenecks Identified:**
1. **High-Volume Cross-Country Congestion (`Cluster 1`):** `3,898` orders—led by *Wonka Bar - Milk Chocolate* (`Wicked Choccy's -> Pacific`, `666` orders, `3,409.4 km`), *Wonka Bar - Triple Dazzle Caramel* (`Wicked Choccy's -> Pacific`, `676` orders, `3,431.7 km`), and *Lot's O' Nuts -> Atlantic* Chocolate corridors (`3,247–3,267 km`)—suffer extreme haul lengths.
2. **Consistently Slow Sugar Routes (`Cluster 5`):** *Sugar Shack* (`MN`) deliveries to `Atlantic` and `Gulf` (*Fun Dip*, *Laffy Taffy*, *SweeTARTS*, *Fizzy Lifting Drinks*) record `5.0–6.0` day mean lead times and `80%–100%` slow-order rates.
3. **Margin-Vulnerable Routes (`Cluster 4`):** *Kazookles* (`96` orders, `$92.75` total profit, `7.69%` margin) cannot absorb transition friction or longer freight hauls.

![Route and Product Clusters](../outputs/figures/fig4_route_clusters.png)

---

## 6. Counterfactual Simulation & Optimization Results

Each `(Product, Region, Ship Mode)` slice was simulated across all 5 candidate factories using the Gradient Boosting baseline adjusted by mode-specific linehaul transit speeds (`Standard: 650`, `Second: 900`, `First: 1,250`, `Same Day: 2,000` km/day), freight elasticity (`$0.00018 / unit·km`), and facility-transition friction (`$0.05 / unit`).

### 6.1 Portfolio KPIs (`speed_weight = 0.60`)
- **Lead Time Reduction (%):** **`16.89%`** (average shipping distance cut by **`25.23%`**)
- **Profit Impact Stability:** **`99.81 / 100`** (`+$1,705.72` net simulated gross profit increase)
- **Scenario Confidence Score:** **`85.38 / 100`**
- **Recommendation Coverage:** **`80.0%`** of SKUs (`12` of `15` products; **`96.96%`** of total order volume)

### 6.2 Top-Ranked Reassignments

| Rank | Product | Current Factory | Recommended Factory | Orders | Lead Time Red. (%) | Distance Red. (%) | Net Profit Delta | Risk |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Wonka Bar - Fudge Mallows | Lot's O' Nuts | **Secret Factory** | `1,818` | `20.67%` | `29.97%` | `+$404.01` | Low |
| 2 | Wonka Bar - Nutty Crunch Surprise | Lot's O' Nuts | **Secret Factory** | `1,810` | `19.77%` | `29.45%` | `+$427.81` | Low |
| 3 | Wonka Bar -Scrumdiddlyumptious | Lot's O' Nuts | **Secret Factory** | `2,062` | `19.84%` | `28.31%` | `+$459.57` | Low |
| 4 | Laffy Taffy | Sugar Shack | **Wicked Choccy's** | `10` | `21.07%` | `29.52%` | `+$3.92` | Medium |
| 5 | Wonka Bar - Triple Dazzle Caramel | Wicked Choccy's | **Secret Factory** | `2,015` | `14.20%` | `21.73%` | `+$209.89` | Low |
| 6 | Wonka Bar - Milk Chocolate | Wicked Choccy's | **Secret Factory** | `2,137` | `13.38%` | `21.60%` | `+$197.40` | Low |
| 7 | SweeTARTS | Sugar Shack | **Secret Factory** | `10` | `15.75%` | `24.96%` | `+$1.31` | Medium |
| 8 | Fizzy Lifting Drinks | Sugar Shack | **Secret Factory** | `6` | `16.62%` | `32.04%` | `+$0.97` | Medium |
| 9 | Fun Dip | Sugar Shack | **Secret Factory** | `3` | `23.20%` | `50.43%` | `+$0.57` | High |
| 10 | Nerds | Sugar Shack | **Wicked Choccy's** | `4` | `18.05%` | `31.62%` | `+$0.48` | High |

![Top Reassignment Recommendations](../outputs/figures/fig5_simulation_recommendations.png)

---

## 7. Strategic Recommendations, Risks & Limitations

1. **Adopt Regional Dual-Sourcing Over Single-Hub Concentration:** While **Secret Factory (IL)** minimizes national average distance for all five Chocolate Wonka Bars, moving `9,842` orders (`96.6%` of total demand) into one plant creates severe capacity and single-point-of-failure risk. Instead, Nassau Candy should transition from *product-locked* rules to **region-routed production**: retain **Lot's O' Nuts (AZ)** for `Pacific` orders (`~986–1,005 km`), **Wicked Choccy's (GA)** for `Atlantic`/`Gulf` orders (`~541–1,234 km`), and route `Interior` and cross-coastal overflow through **Secret Factory (IL)**.
2. **Protect Thin-Margin & Low-Volume SKUs:** *Kazookles* (`7.69%` margin, `-$17.40` simulated profit loss if moved) and *Wonka Gum* (`-$26.59`) should **remain in their current factories**. Low-volume Sugar products (`3–10` orders; Scenario Confidence `32–42 / 100`) should undergo pilot runs rather than immediate capital reallocation.
3. **Methodological Limitations:** Historical lead times reflect carrier `Ship Mode` SLAs rather than true distance elasticity (`r = 0.00251`), and destination geocoding relies on state/province centroids rather than street-level addresses. Live carrier rate cards and factory capacity constraints should be ingested in Phase 2.
