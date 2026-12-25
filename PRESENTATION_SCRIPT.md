# Presentation Script (Simple & Easy to Read)
**Presenter:** Chan Panha  
**Deck:** [Cambodia_FX_Exports_Presentation.pptx](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/Cambodia_FX_Exports_Presentation.pptx) (13 slides — matches the 8-section rubric order)  
**Total Speaking Time:** About **7.5 to 8.5 minutes** (including the 2-minute live demo)

---

## Before You Start: Quick Tips & Pronunciation

- **Read slowly.** Every sentence below is short, so take a small breath at each period.
- **Pause** where you see **`[PAUSE]`**. It makes you sound calm and confident.
- **You do not need to memorize.** Just look at the screen and follow the bold cues.

| Word | How to Say It |
| :--- | :--- |
| **Volatility** | *vah-luh-TIL-ih-tee* (means: jumps up and down a lot) |
| **Naïve Bayes** | *nye-EEV BAYZ* |
| **Bayesian** | *BAY-zhun* |
| **Regularization** | *reg-yoo-luh-rye-ZAY-shun* |
| **Ablation** | *ab-LAY-shun* (means: test by removing one feature) |
| **Streamlit** | *STREEM-lit* |

---

## Slide 1 — Title & Introduction *(~25 sec)*

Good morning / good afternoon, everyone.

My name is **Chan Panha**.

Today, I will present my final project for both **AI101** and **AI102**.

The topic is: **Exchange Rate Volatility and Cambodian Export Risk**.

In simple words, I want to see what happens to Cambodia's exports when world currencies jump up and down.

I used **20 years of real data**, from 2006 to 2026. That is **243 months** in total.

**[PAUSE]**

Let's start with the problem statement.

**[CLICK NEXT SLIDE]**

---

## Slide 2 — Problem Statement *(~40 sec)*

First, here is an important question.

Cambodia sells most exports in **US dollars**. So why do exchange rates still matter?

There are **three reasons**.

**[POINT TO LEFT CARD]**  
First, **buyer currencies**, like the Euro, Yen, and Yuan. Foreign buyers earn Euros, not dollars. When the Euro swings wildly, buyers are scared and may delay orders.

**[POINT TO MIDDLE CARD]**  
Second, **competitor currencies**, like Vietnam, Thailand, and China. If their money gets weaker, their factories become cheaper than Cambodia. Because Cambodia uses US dollars, we cannot lower our currency price.

**[POINT TO RIGHT CARD]**  
Third, **local costs in Riel**. Some farm exporters pay farmers in Riel, even though they earn dollars. The National Bank keeps Riel very stable.

So my main question is: **When partner currencies are unstable, do Cambodian exports slow down?**

**[CLICK NEXT SLIDE]**

---

## Slide 3 — Objectives & Architecture *(~35 sec)*

To answer this question, I built **one Streamlit app** with **two parts**.

**[POINT TO LEFT CARD]**  
The first part is **AI102 — Machine Learning**. It learns from past data to **predict** export slowdowns. We test 5 models without data leakage.

**[POINT TO RIGHT CARD]**  
The second part is **AI101 — Artificial Intelligence**. It uses a **Bayesian Network** and **simple rules** to test "what-if" scenarios and give clear advice.

**[POINT TO BOTTOM PIPELINE]**  
At the bottom, you can see the full flow:  
Public data goes in. Python cleans the data. Then our ML and AI models run. Finally, everything shows up inside a **3-tab Streamlit app**.

**[CLICK NEXT SLIDE]**

---

## Slide 4 — Dataset & Data Sources *(~35 sec)*

Next, how did I collect the data? I used **two free public sources**.

**[POINT TO LEFT CARDS]**  
First, the **IMF database**. It gives me **260 months** of official Cambodia export numbers in US dollars, from 2005 to 2026. I chose monthly data instead of yearly data, so the models have enough rows to learn.

Second, **Yahoo Finance**. It gives me about **5,700 daily prices** for six currencies against the US dollar: Euro, Yuan, Thai Baht, Vietnamese Dong, Japanese Yen, and Cambodian Riel.

**[POINT TO RIGHT CHART]**  
This chart shows why I picked those currencies. The **USA** is **41.7%** of exports. The **Euro Area** is **14.2%**. **Vietnam** is **12%**. **China**, **Japan**, and **Thailand** follow right after.

**[CLICK NEXT SLIDE]**

---

## Slide 5 — Tools & Technologies *(~30 sec)*

Here are the **tools** I used to build the whole project in Python.

**[POINT TO TOP LEFT]**  
For **data and cleaning**, I used **Python 3.12**, **Pandas**, **NumPy**, and **Requests** to pull data from the IMF and Yahoo APIs.

**[POINT TO TOP RIGHT]**  
For **AI102 Machine Learning**, I used **scikit-learn**, with **Pipeline**, **StandardScaler**, and **TimeSeriesSplit**.

**[POINT TO BOTTOM LEFT]**  
For **AI101 and charts**, I used **NetworkX** for the Bayesian Network graph, plus **Plotly** and **Matplotlib** for visuals.

**[POINT TO BOTTOM RIGHT]**  
Finally, I built the interactive app with **Streamlit**, ready to share online using **GitHub** and **Streamlit Cloud**.

**[CLICK NEXT SLIDE]**

---

## Slide 6 — Data Cleaning *(~45 sec)*

Before training any model, I cleaned the data in **four steps**.

- **Step 1:** I changed every currency to the same direction — **foreign money per \$1 US dollar**. So a positive move always means that foreign currency got weaker.
- **Step 2:** I calculated **monthly volatility** from daily changes. This turns daily jumps into one yearly percentage number.
- **Step 3:** I removed bad data spikes bigger than **15% in one day**. I removed **49 glitches** in total.
- **Step 4:** I used **year-over-year export growth** to remove seasons. I also shifted currency data back **1 to 3 months**, because buyers react slowly.

**[POINT TO BOTTOM LEFT]**  
In the end, I have **243 clean months** with **zero missing values**. About **30%** are slowdowns, and **19%** are negative drops.

**[POINT TO YELLOW BOX]**  
One important finding: Yahoo Finance shows **15.4%** volatility for the **Cambodian Riel**. That is just noisy quote data, not real life. So I removed **KHR** from the ML models.

**[CLICK NEXT SLIDE]**

---

## Slide 7 — Analysis Design (Models Used & Why) *(~35 sec)*

Now, let's look at the **Machine Learning** setup.

**[POINT TO LEFT BOX]**  
To be honest and fair, I followed strict rules:
- I used **5-fold TimeSeriesSplit** — train on the past, test on the future. Never random shuffle.
- I put **StandardScaler inside a Pipeline** so future data never leaks in.
- I measured **ROC-AUC, PR-AUC, and F1** — not just accuracy.

**[POINT TO RIGHT LIST]**  
I compared **five models**, from simple to complex:
1. **Logistic Regression** as my simple baseline.
2. **Naïve Bayes**, which works very well on small data.
3. A **small Decision Tree** for easy-to-read rules.
4. **SVM**, a smooth boundary model.
5. A **small Neural Network (MLP)**, to see if deep learning helps here.

**[CLICK NEXT SLIDE]**

---

## Slide 8 — Dashboard & Visualizations *(~1.5 to 2 min)*

Next is our **interactive Streamlit dashboard**.

*(Tip: You can do the live demo right here, OR just describe the 3 tabs in 20 seconds and show the live app after Slide 13.)*

**[SWITCH TO STREAMLIT APP IN BROWSER]**

1. **Top section:** "At the top, we see our key numbers — 243 months of data, latest monthly exports, and our best ML score."
2. **Tab 1 — Data & FX Explorer:** *(Click Tab 1)*  
   "In Tab 1, you can see Cambodia's exports over 20 years, our top export partners, and the currency volatility chart. We also include an honest note about why Riel data from Yahoo is noisy."
3. **Tab 2 — ML & Live Sliders:** *(Click Tab 2)*  
   "In Tab 2, we have the model comparison chart, the regularization curve, and the error analysis table. At the bottom, you can move the sliders to test a custom currency scenario across all 5 ML models." *(Move one slider slightly, wait 1 second.)*
4. **Tab 3 — Bayesian What-If:** *(Click Tab 3)*  
   "Finally, Tab 3 is my favorite. Watch the diagram, the risk bar, and the advice boxes."
   - *(Click **Preset: Calm Regime**)* "In a calm market, risk is **18.6%** — normal operations."
   - *(Click **Preset: Euro Shock**)* "In a Euro shock, risk rises to **30.8%** — watchlist."
   - *(Click **Preset: Global FX Storm**)* "In a global FX storm, risk jumps to **56.9%**, and all high-risk logic rules turn red with clear advice."

**[SWITCH BACK TO SLIDES & CLICK NEXT SLIDE]**

---

## Slide 9 — Results: ML Benchmark & Ablation *(~45 sec)*

Now let's review the **exact results** for predicting **Export Slowdown** (growth below 5%).

**[POINT TO CHART]**  
Look at the colored bars. **Naïve Bayes** is number one with **0.645 AUC**. **Logistic Regression** is close behind at **0.629**. And the **Neural Network** is lower, at **0.582**.

**[POINT TO RIGHT CARDS]**  
There are three big lessons on the right.

First, **simple models beat the neural network** on 243 months of data.

Second, compare the **gray bars** (FX only) with the **blue bars** (FX plus last month's export growth). Currency alone is weak — close to random 0.50. Adding **past export growth** boosts every model by **0.09 to 0.17 AUC**.

Third, look at the red card. On rare negative exports, **SVM gets 80% accuracy but 0.00 F1**. It just guessed "normal" every time. That is why accuracy alone can fool us.

**[CLICK NEXT SLIDE]**

---

## Slide 10 — Results: Drivers & Regularization *(~40 sec)*

Let's look inside **Logistic Regression**.

**[POINT TO LEFT CHART]**  
On the left, **prior export growth** is the biggest bar (**−1.12**). If exports grew fast last month, slowdown risk is much lower.

For currencies, look at the red bars: **CNY/USD (+0.29)** and **EUR/USD (+0.19)**. When the Yuan or Euro gets **weaker** against the dollar, Cambodia's slowdown risk goes **up**. That matches real life.

**[POINT TO RIGHT CHART]**  
On the right is **L2 regularization** from AI102 Module 4. When we increase the penalty `alpha`, the weight size shrinks from **2.62 down to 0.15**. Our best test score peaks at **alpha = 10**, with **0.631 AUC**.

**[CLICK NEXT SLIDE]**

---

## Slide 11 — Results: Error Analysis & Honest Limits *(~40 sec)*

It is also important to check **where our models failed**.

**[POINT TO TOP CHART]**  
This chart shows 20 years of Cambodia export growth. The biggest drops were **not** caused by exchange rates:
- In **2014**, exports dropped **38%** because of **garment factory strikes**.
- In **2021**, exports dropped **30%** because of **COVID-19 lockdowns**.

**[POINT TO BOTTOM CARDS]**  
Our two biggest mistakes prove this:
- In **August 2011**, a sudden Yuan data spike caused a **100% false alarm**, even though exports grew fast.
- In **March 2020**, COVID hit suddenly while currencies were calm, so the model only predicted **8.4%** risk.

And honestly, with only **243 rows**, simple models work better than big neural networks.

**[CLICK NEXT SLIDE]**

---

## Slide 12 — Results: AI101 Bayesian Network & Logic Rules *(~45 sec)*

Finally, here are the **AI101 results**.

**[POINT TO DAG DIAGRAM]**  
This is a **Bayesian Network**. It maps simple cause and effect:  
Euro, Yuan, and regional volatility feed into **FX Pressure**. Then **FX Pressure** and **Prior Momentum** feed into **Export Slowdown risk**.

Unlike ML models, a Bayesian Network lets you leave any box as **"Unknown"**. It calculates the exact probability using all **324 combinations**.

**[POINT TO RIGHT BARS]**  
Look how clearly the risk changes:
- In a **Calm** market, slowdown risk is only **18.6%**.
- In a **Euro Shock** with unknown momentum, it rises to **30.8%**.
- In a **Compound Shock**, it jumps to **56.9%**.

**[POINT TO BOTTOM GREEN BOX]**  
Then our **symbolic logic rules** turn that risk into plain advice — like **hedge Euro orders**, **watch regional competitors**, or **keep extra cash**.

**[CLICK NEXT SLIDE]**

---

## Slide 13 — Conclusion & Future Work *(~30 sec)*

To finish, here are **three main takeaways**:
1. Even though Cambodia exports in US dollars, **partner currency moves still matter** — especially weaker Yuan and Euro.
2. On **small datasets**, simple models like **Naïve Bayes** and **Logistic Regression** beat a neural network.
3. Adding a **Bayesian Network and logic rules** makes the risk **easy to explain and use**.

In the future, I would add official **National Bank KHR rates**, global demand data like **PMI and oil prices**, and **EU-only export models**.

Thank you for listening! I am happy to answer any questions.

---

## Backup Q&A Script (Short & Simple Answers)

**1. "If Cambodia uses USD, why did you check Euro, Yuan, and Baht?"**  
> "Because buyers earn Euros, and competitors like Vietnam and Thailand use Dong and Baht. When their money gets weaker, Cambodian goods look more expensive."

**2. "Why did you remove Cambodian Riel (KHR) from the ML models?"**  
> "Yahoo Finance shows 15.4% volatility for Riel, which is just noisy quote data. Real NBC rates are very stable. Removing fake noise gave cleaner models."

**3. "Why didn't you use random KFold?"**  
> "Because this is time-series data. Random KFold uses future months to predict the past, which is cheating. TimeSeriesSplit always tests on future months."

**4. "Why did the Neural Network lose to Naïve Bayes?"**  
> "Neural networks need lots of data. We only have 243 monthly rows, so simpler models avoid overfitting and work better."

**5. "How is the Bayesian Network different from Naïve Bayes?"**  
> "Naïve Bayes keeps everything in one flat layer and assumes features are independent. Our Bayesian Network shows a cause-and-effect map, and it can handle 'Unknown' inputs easily."
