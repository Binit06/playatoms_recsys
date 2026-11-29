### One Page Summary

#### Problem
As we know atoms is a swipe-able feed of infinite scroll able games that consist of games with timing between 1 to 3 mins. It has more or less taken inspirations from TikTok's infinite video scroll and game mechanics that are more of roblox style small games.

I have divided atoms into two different layers as per my assumptions
1. **Application Layer** : Consists of preview videos, swipes, watch time, and **Play Now** taps
2. **Game play Layer** : Consists of session_duration, leader board, score_percentile, replays, shares, friend challenges

The problem lies with how a game is perceived a game can have a very flashy video to trick the users to tap into a weakly made game, and while at the same time the game might actually be good but just too hard for the skill set of the user, with the way the app is designed the system must be able to handle fast personalised swipes alongside a good recommendation list for users with cold start.

#### Core Insight

I have used the core idea of separating the question "Did the Video get a tap?" from "Was the game actually fun after the tap?" and then break down the engagement into more purposeful questions while at the same time separating the `long term baseline` with `recent baseline`.

Since for people preferences change with time, using the full user history for giving recommendation will always take into consideration the things that user had liked in the past while more or less ignoring the preferences that user might have as of now.

An important distinction is that in the feed log `86.8%` of the impression yield a gain of `0` while replays and shares yield a gain of `7`. Upon putting correlation will be dominated by 0's and low quantiles will just collapse to 0.

The idea was to adapt an Water Supply Forecast Rodeo architecture that gave the idea for separating the `past season score` and `7-day score deviations` we can get much more better predictions.

Upon applying these ideas alongside adding various factors into the relation, for instance skill, play time, friends and game correlations into a code the final `NDCG@5` score improve from the baseline **`0.4032`** to **`0.5218`** and improved the result for `cold user NDCG@5` from **`0.3800`** to **`0.4397`**.

#### Summary of System and Prototype

- **Architecture** : Use of cat boost for using boosting method to improve the result rather than using a deep neural network because with more amount of relation it is better to improve on the result of the previous model and work up with the same.
- **Prototype Progression** :
	1. The plan has been mostly divided into various hypothesis that tells a thing and works on that and checks the result
	2. There are 4 hypothesis on the problem and each one develops on the other
		1. **Base Line** : Basic Cat Boost + static metadata (no new relations)
			- This was just to confirm the efficiency of Cat Boost on the problem
			- Result: `NDCG@5` score **`0.4051`**
			- Expected? Yes, since no new relation was formed its not fair to expect any significant improvement even with Cat Boost
		2. **Hypothesis 1** : Dual Window z-score deviation (Season vs 7-days)
			- This implemented the idea of separating the all time preference from the recent preferences.
			- Being the most important idea in the architecture
			- Result: `NDCG@5` score **`0.4758`**
			- Expected? Somewhat, even though the data was not yet linked to give preferences by linking to friends and various other relations it still showed a good growth in the score
		3. **Hypothesis 2** : 3 - regime gain checks `log1p(gain)` and `q90`
			- This was hypothesised because of the main issue of most of data being sparse and was just moving the entire relations to collapse to zero most of the time
			- Result: `NDCG@5` score **`0.4749`** 
			- Expected? No, the score reduced somewhat but it did gave an insight that using `log1p(gain)` independent was actually giving better results.
		4. **Hypothesis 3** : giving the model a short term memory for cold user recs
			- The previous hypothesis took into consideration either a complete global recommendation system along side a past 7 days to determine the recommended games
			- This is good for requirements where there is a good user history but for cold starts with low history to severely changing user moods it is not a good feed.
			- The idea of the hypothesis is to track the user and game history in recently viewed games and then the score is updated for recs
			- Result: `NDCG@5` score **`0.4856`**, `Cold Start NDCG@5` score **`0.4038`**
			- Expected? Yes, the cold start score was improved based on the details but not that much since there has not been established relation with other users.
		5. **Hypothesis 4** : Linking friends, skill, difficulty, clickbait filter, hygiene etc.
			- These were the last remaining strands that are the requirements for the model to get a good idea by establishing more clear relations
			- Result: `NDCG@5` score **`0.5218`**, `Cold Start NDCG@5` score **`0.4397`** 
			- Expected? Yes, this is the highly expect result as the final score improved significantly.

### Part 1: Research and Adaptation

1. **Roblox - Graded `NDCG Engagement` & Behavioural Inference** :
	- **Idea** : Rather than binary click label, roblox grades relevance by sustained downstream playtime and avoids relying purely on sparse creator tags by reading actual player behaviour.
	- **Adaptation** : Atoms already has a structured game attributes and deep game play events. I graded outcomes using `gain = 2^relevance - 1` so that ranking can be more clear and optimised
2. **TikTok - Dual Layer Signal Separation & Real Time In Session Feedback** :
	- **Idea** : Short Videos feeds separate passive preview consumption from active commitment, and re rank immediately within a session as mood shifts
	- **Adaption** : The idea is to treat the feed as an **Application Layer** with skips on some game penalising the score and even a single play now in top 3 recommendations gives more weight to that category
3. **Driven Data WSFR 1st Place submission on Water Supply Forecast Rodeo** :
	- **Idea** : Combine Cat Boost's native categorical feature interaction with normalised z-score deviation across both long-term **season** and a **recent** window + multi-quantile regression on `log` transformed targets
	- **Adaptation** : Adapted the idea of `log(volume)` to `log1p(gain)` and replace low quantiles since most of the impression have a gain of zero and added 3 objectives; `play floor`, `expected engagement`, `tail upside`.

### Part 2: Understanding User Behaviour

#### 1. Which behaviours best indicate genuine game preference?
Replays, shares and challenges (`relevance = 3`) alongside completion (`relevance = 2`) are the best positive signals, followed by sustained play (`>=20s`) and repeat plays across different days. 

#### 2. How do you tell a game someone enjoys *watching* from one they enjoy *playing*?
We can separate the **Video Pull Rate** (`P(play_now | impressions)` and `watch_ms`) from **Game play Payoff** (`E(gain | play_now = 1)` and `time < 20s`) 

This can help in determining things like 
- High Video Pull rate but low game play off - flashy preview but trash game
- High Video Pull rate with high game play off - a good game
- Low Video Pull rate with high game play off - hidden gem
- Low Video Pull rate with low game play off - absolute trash
#### 3. How do you find favourites without trapping users in a filter bubble?
1. **Subtract game baseline** : the idea is if a game is globally popular that means it has a high gain rate in general so if a user say `Alice` plays the game he will also have a gain of `x` which would trick the model to think that `Alice` really loved the game but this might not have been the case so we do this
	- `user_outcome - game_mean_gain` this personalises the game to `Alice`
2. **Recency Window**: give more weight to the games that the user has been playing recently `specificially within 7 days as per the assumption made by me`.

#### 4. How do you notice a change of mood within a single session?
When creating the data we track the last 3 impression that the user has made and fill in the interactions that has happened against the users own historical baseline (`pref_tap_dev = pref_tap_rate - u_tap_rate`) this would compare the general game tap rate with the general user tap rate. 

If `Alice` who generally plays puzzle skips two puzzle heavy games in `<2s` and taps some other game type in that time that puzzle games are immediately down weighted for future recommendations and fast action games can be boosted.

#### 5. How do you avoid wrong conclusions from noisy or incomplete behaviour?
1. **Deduplication** : remove repeated log rows and ignore data with blank / missing playtime rather than penalising it as a quit.
2. **Skill vs Dislike separation** : it would be more important to differentiate a game that is hard from a game that is bad.

### Part 3: System Architecture
```mermaid
flowchart TB
    subgraph Offline["1. Offline Pipeline"]
        direction LR
        Logs["Event Logs & Static Tables<br/>Impressions · Plays · Friends · Games"]
        Agg["Feature Engineering<br/>Season + 7d Deviations<br/>Skill × Difficulty · Attribute Residuals · Social Graph"]
        Train["CatBoost Training<br/>P ≥ 1 Logloss · Gain RMSE · Q90"]
        Model["Model Artifacts (.cbm)"]

        Logs --> Agg --> Train --> Model
    end

    subgraph Store["2. Online Feature Store"]
        direction LR
        User["User Profile<br/>Taste Hash"]
        Game["Game Profile<br/>Quality & Attribute Stats"]
        Session["Session State<br/>Last 3–5 Events"]
    end

    subgraph Serving["3. Online Serving · <100ms / swipe"]
        direction LR
        Req["Swipe Request"]
        Cand["Candidate Generation<br/>~100 Games<br/>Popularity · Attributes · Friends<br/>Replay · UCB"]
        Join["Real-Time Feature Join"]
        Rank["CatBoost Scoring<br/>Multi-Regime + Exploration<br/>+ Diversity Re-Ranking"]
        Resp["Ranked Game"]

        Req --> Cand --> Join --> Rank --> Resp
    end

    Agg --> User
    Agg --> Game

    User --> Join
    Game --> Join
    Session --> Join
    Model --> Rank

    Resp -.->|"Impression / Play"| Session
    Resp -.->|"Event Stream"| Logs
```
1. **User Understanding** : 
	- A player's profile uses these groups to determine a profile hash
	- **discovery** (`watch_ms`, `play_now` tap rate)
	- **gameplay** (`season` + `7-day residual gain`, `score_percentile`)
	- **social** (`friends`)
2. **Game Understanding** :
	- The game is represented using static metadatas (`mecahnic`, `family`, `theme` etc.)
	- `video_pull_rate` is used as a metric to determine factors such as how much a video brings user into the game
	- `gameplay payoff` is used to determine is the game actually good.
3. **Candidate Selection** :
	- **Candidate Generation** : pulling about 100 candidate from all the games by using factors such as `user-attribute matches`, `friend played games`, `favouraite repeats`, `under exposed games`.
	- **Ranking** : These data are then scored in one batch with Cat Boost.
	- **Why & Trade Offs** : At around 50k -> 500k MAU and only 2 engineers, GBDTs over tabular features are way more easier to build, debug and explain then deep neural networks or sequence transformers.
4. **Exploration vs Exploitation** : 
	- Instead of a flat new-game quota, use **attribute-initialized Thompson Sampling** on play rate (`Beta(alpha_0 + plays, beta_0 + skips)` initialized from the game's `family + mechanic` prior): new games have wide variance so they win exploration naturally, bad games drop out quickly as skips arrive, and variance shrinks smoothly after ~30–50 impressions.
	- Log the exposure propensity `p_expose` alongside each impression so offline evaluation and retraining can inverse-propensity weight (`IPS`) samples instead of reinforcing the old feed's popularity bias.
5. **Cold Start (brand new user & brand new game)** :
	- **New User (Swipes 1–3 & beyond)** : On Swipe 1 (`0` history, `0` prefix), use `platform`, friend signals (if present), and serve a broad-appeal, low-quick-quit (`g_qq_rate`), moderate-difficulty (`2–3`) game to avoid an early frustration quit. Update Redis after *every* swipe (not just after 3): if Swipe 1 is skipped fast, Swipe 2 jumps to a different `family`/`pace` to probe across genres; once 3+ events exist, prefix features take over.
	- **New Game** : Falls back to `family`/`mechanic` priors (`g_fam_dev`, `g_mech_dev`), `editorial_stars`, `difficulty`, and CatBoost's native categorical features until Thompson Sampling gathers `>=30` impressions.
6. **Continuous Learning** :
	- **In-session (real-time)** : every swipe updates the live session prefix list that could be stored probably in redis so that the very next swipe can determine the current mood.
	- **Batch** : user / game counters can refresh at a certain interval everyday to improve the recommendation for the data gathered on that day.
7. **Explicit Offline vs. Online vs. Storage split** :
	- **Runs Offline** : tasks such as log deduplication, dual window feature aggregation, and model training
	- **Runs Online** : Candidate Generation, user / game lookup, batch scoring
	- **Stored** : static game metadata, friends graphs, pre-computed user / game profiles, trained .cbm models.
### Part 4: Measuring Quality

1. **Primary Metric** : 
	- **`NDCG@5`** with exponential gain `2^relevance - 1` for offline data 
	- sum of `>20s` plays, completions, and replays/shares/challenges per 100 feed impressions for **online** recommendation
2. **Supporting Metrics** :
	- **Post Tap Conversion** - user impression of the game after he tap plays
	- **Cold User `NDCG@5`** - new users must have good recommendations
	- **New Game Impression Share@5** - ensures catalogue always shows new games
3. **How to beat a simple baseline** :
	- **Offline** : using good boosting models to compare various relations and improve prediction based on the already available data
	- **Online** : randomised A/B testing
4. **How the primary metric could backfire & Mitigation** :
	- **Failure** : with game relevance equal to 3 the gain gets up to 7, the ranker can over exploit a tiny pool of addictive games for a set of users and that would raise the short term `Gain@5` leading to a limited catalogue for recommendation/
	- **Mitigation** : It would be better to have a minimum slot available that just shows new games not based on recommendation but just to give them a bit of spawn on the top so that variety always stays in the game.

### Part 5: Prototype Result and Honest Evaluation

#### What worked
Most of the code has been built incrementally in the submissions
1. **Hypothesis 1 (`0.4051` to `0.4758`)** : Adding dual window score (`season` and `7-day`) and residual user attribute taste drove the jump.
2. **Hypothesis 3 (`0.4758` to `0.4856`)** : Adding the short term memory for the three games that were played very recently in a session to predict an output actually took a lot more into mood swings and cold user recommendation improvement
3. **Hypothesis 4(`0.4856` to `0.5218`)** : Adding the links and relation to `friends.csv` and `Skill x Difficulty` per attribute + removing duplication and adding other simple relations.
#### What Did Not Work
1. **Hypothesis 2 (`0.4758` to `0.4749`)** : Quantiles with `< 0.8` collapsed towards 0 and before adding prefix / user game feature the data under performed on the cold start as well
2. **Over Engineered LightGBM** : Before using Cat Boost and using a source as a reference there a bit of over engineering done with LightGBM and it led to the score falling to **`0.3891`**.

#### Why Offline `NDCG@5` Is Only a Weak Proxy for Real Quality
1. As mostly noted training on this data the `new_game_share@5` did not improve that much across various training sessions.
2. Mood on a game is tracked independently we never track what was the user mood on the previous games.
3. We only recommend games based on user history and likes and we have never recommended a game that gives the user a dopamine to come back next day.

### Part 6: Judgement

#### What would you deliberately *not* build in v1, and why?
I won't go on to create a deep neural network, with various other complex top level recommendation system in v1. Things are improved with time not in one go we find an error iterate over it and then update the system that's how v2 is created not just create something complex at one go.

#### What are you least sure about in your design?
I am not sure if my design actually recommends game correctly based on skill and difficulty because to be honest these are just relations created alongside each other and also I am not sure if the games recommended can actually retain users for a long term.

#### Where did AI tools get something wrong while you worked, and what did you change?
1. **Feature Bloat** : AI added things like SVD and item-item co play features that looked cool and sophisticated on paper but dropped the validation `NDCG@5` by **`-0.0176`**. I reverted back to my general way of hypothesising and implementing.
2. **Literal Quantile Porting** : When said to port the structure of `WSFR` into the system while replacing some of the attributes with base attributes for game prediction it ported the quantile logic of `WSFR`  leading to it starting to relating most of the gains to near `0`. I had to change it to remove the quantiles below 0.8 and replace it with `binary relevance` and `expected log outcome` with giving less weight to the final quantile.

### References and AI Disclosure
* **Roblox:** *Scaling Game Recommendations at Roblox* / `NDCG Engagement` — https://arxiv.org/pdf/2502.06802
* **TikTok:** *Understanding the Impact of TikTok's Recommendation Algorithm on User Engagement* — https://www.researchgate.net/publication/382423048_Understanding_the_Impact_of_TikTok%27s_Recommendation_Algorithm_on_User_Engagement
* **DrivenData Water Supply Forecast Rodeo (1st Place `submission_src`):** CatBoost multi-regime architecture & dual-window deviations — https://github.com/drivendataorg/water-supply-forecast-rodeo/tree/main/forecast/1st%20place/submission_src
* **AI Tools Disclosure:** Used an AI coding assistant for exploratory data checks, creating architecture diagram from the code, debugging (key `bugs`, `LD_LIBRARY_PATH` environment issues), structuring incremental Cat Boost hypothesis scripts in `submission/`, and drafting/proofreading the submission documentation. All hypotheses, design decisions, and validation runs were reviewed and verified manually.