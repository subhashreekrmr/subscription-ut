# Databricks notebook source
# =============================================================================
# Usage -> entitlement mapping
#
# Idea: never score 27M interactions. Score the much smaller set of distinct
# (entitlement set, page content) combinations, then join the answer back once.
#
#   DIRECT              the page's route maps to exactly one product the user holds
#   GENERIC_PAGE        login / home / search etc. - no product should be assigned
#   SINGLE_ENTITLEMENT  the user holds only one product, so there is no choice
#   RULE                word-overlap score, used only if it proves accurate enough
#   ML                  model ranks the products the user holds, confident answers
#   ML_LOW_CONFIDENCE   best guess is stored, but not assigned
#   NO_ENTITLEMENT      no product found for this user / contract
#
# Interaction dates are used only for (a) the read filter and (b) one min/max
# per user, to discard entitlements that never overlapped the user's activity.
#
# Use a cluster where spark.ml is available (a dedicated ML-runtime cluster is
# the safe choice).
# =============================================================================
from functools import reduce

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# COMMAND ----------
# ---------------------------------------------------------------- 0. CONFIG ---
dbutils.widgets.dropdown("ENV", "dev", ["dev", "qa", "prd"], "ENV")
dbutils.widgets.text("START_DATE", "2026-01-01", "Usage from (inclusive)")

ENV = dbutils.widgets.get("ENV")
START_DATE = dbutils.widgets.get("START_DATE")

DB = f"{ENV}_restricted.usage_analytics"
# One source of truth for the bucket, so ENV and bucket can never disagree.
STORAGE_ROOT = f"s3://plt-dswb-restricted-data-{ENV}-use1-s3/{ENV}_restricted/usage_analytics"
# STORAGE_ROOT = None        # -> managed tables

USAGE_TBL = f"{DB}.spot_map_core_usage_wrapper"
ENT_TBL = f"{DB}.entitlements_master"
MAP_TBL = f"{DB}.core_product_location_map"
PREFIX = "entmap_"           # every table this job writes starts with this

# Which entitlement column holds the same number as usage.contractnumber?
# Section 3 prints the overlap for each option. Check it before trusting output.
ENT_CONTRACT_COL = "Primary_Identifier"

# Pages that belong to no product. Matched against the normalised URL.
GENERIC_URL_REGEX = r"^$|(^|/)(home|login|logout|signin|search|settings|profile|help|support|notifications)$"

# location-map product name -> NORMALIZED_PRODUCT_KEY, where the names differ.
# Section 3 prints the names that need an entry.
ROUTE_PRODUCT_XWALK = {
    # "Market Insights": "PLATTS MARKET INSIGHTS",
}

RULE_WEIGHTS = {"f_service": 3.0, "f_commodity": 3.0, "f_ptype": 2.0,
                "f_content": 2.0, "f_route": 2.0, "f_location": 1.0, "f_url": 1.0}
RULE_MIN_MARGIN = 1.0        # best product must beat the second by this much

TARGET_PRECISION = 0.90      # RULE and ML are only used above this, on held-out contracts
MIN_SUPPORT = 50             # held-out cases needed before a threshold is believed
NEGATIVES = 5                # wrong products sampled per labelled example
MAX_LABELS = 500_000         # cap per split; more adds cost, not accuracy
SMOOTHING = 5.0              # higher = trust rare page/product co-occurrence less
RUN_DIAGNOSTICS = True

STOPWORDS = ["PLATTS", "SPGLOBAL", "GLOBAL", "THE", "AND", "OF", "FOR", "IN", "ON", "TO",
             "SERVICE", "SUBSCRIPTION", "PRODUCT", "PACKAGE", "CORE", "CONNECT", "COM", "WWW", "HTTPS"]

spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
# Broadcast joins stay ON. The only explicit broadcasts below are tiny tables.

# COMMAND ----------
# --------------------------------------------------------------- 1. HELPERS ---
def save_stage(df, name):
    """Write a stage once and read it back. Replaces .cache(): it survives a
    cluster restart and stops Spark recomputing the whole chain."""
    full = f"{DB}.{PREFIX}{name}"
    w = df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    if STORAGE_ROOT:
        w = w.option("path", f"{STORAGE_ROOT}/{PREFIX}{name}")
    w.saveAsTable(full)
    return spark.table(full)


def clean(col):
    return F.coalesce(F.trim(F.col(col).cast("string")), F.lit(""))


def norm_id(col):
    """Contract numbers: ' 00123 ', '123.0' and '123' become the same value."""
    x = F.regexp_replace(F.upper(clean(col)), r"\.0+$", "")
    return F.regexp_replace(x, r"^0+(?=.)", "")


def norm_key(c):
    return F.trim(F.regexp_replace(F.upper(F.coalesce(c, F.lit(""))), r"[^A-Z0-9]+", " "))


def tokens(c):
    """Distinct whole words, without noise words or a plural S."""
    words = F.transform(F.split(norm_key(c), " "), lambda t: F.regexp_replace(t, r"(?<=.{3})S$", ""))
    stop = F.array(*[F.lit(s) for s in STOPWORDS])
    return F.array_distinct(F.filter(words, lambda t: (F.length(t) >= 2) & ~F.array_contains(stop, t)))


def norm_url(c):
    """Full URL or route pattern -> comparable path.
      https://host/#platts/article/123?x=1  -> platts/article/*
      /platts/article/:id                   -> platts/article/*
    Text after '#' is kept when it holds the page path (single-page apps)."""
    u = F.lower(F.trim(F.coalesce(c, F.lit(""))))
    u = F.regexp_replace(u, r"^[a-z][a-z0-9+.\-]*://[^/#?]*", "")
    u = F.regexp_replace(u, r"^[a-z0-9.\-]+\.(com|net|org|io)(:\d+)?(?=[/#?]|$)", "")
    frag = F.regexp_extract(u, r"#(.*)$", 1)
    path = F.regexp_replace(u, r"[?#].*$", "")
    use_frag = (frag != "") & (frag.contains("/") | path.isin("", "/"))
    u = F.when(use_frag, F.regexp_replace(frag, r"\?.*$", "")).otherwise(path)
    u = F.regexp_replace(u, r"^[!/]+|/+$", "")
    u = F.regexp_replace(u, r"/{2,}", "/")
    # ids and route parameters -> *
    u = F.regexp_replace(
        u, r"(^|/)(\d+|[0-9a-f]{8}-[0-9a-f\-]{27}|[0-9a-f]{16,}|:[^/]+|\{[^/}]+\})(?=/|$)", "$1*")
    return F.regexp_replace(u, r"(/\*)+$", "")


def share(a, b):
    """Share of a's words found in b (0 when a is empty)."""
    return F.when(F.size(a) > 0, F.size(F.array_intersect(a, b)) / F.size(a)).otherwise(F.lit(0.0))


def as_text(df, col):
    """location-map columns may be string, array or struct."""
    t = dict(df.dtypes)[col]
    if t == "array<string>":
        return F.concat_ws(" ", F.col(col))
    if t.startswith(("array", "struct", "map")):
        return F.to_json(F.col(col))
    return F.col(col).cast("string")


USER = ["contract_n", "email_n"]
CONTENT = ["url_n", "service_line_n", "commodity_n", "product_type_n", "product_content_n", "location_n"]

# COMMAND ----------
# ------------------------------------------ 2. COLLAPSE USAGE TO DISTINCT KEYS ---
# Direct comparison on the column (not year(col) >= 2026) lets Delta skip files.
usage = (
    spark.table(USAGE_TBL)
    .filter(F.col("InteractionDate") >= F.lit(START_DATE).cast("date"))
    .withColumn("contract_n", norm_id("contractnumber"))
    .withColumn("email_n", F.lower(clean("user_email")))
    .withColumn("url_n", norm_url(F.coalesce(F.col("_URL"), F.col("_shortURL"))))
    .withColumn("service_line_n", norm_key(F.col("service_line")))
    .withColumn("commodity_n", norm_key(F.col("Commodity")))
    .withColumn("product_type_n", norm_key(F.col("product_type")))
    .withColumn("product_content_n", norm_key(F.col("Product_Content")))
    .withColumn("location_n", norm_key(F.col("Loacation_On_Platts_Connect")))   # sic: source spelling
    .withColumn("content_id", F.xxhash64(F.concat_ws("\u0001", *CONTENT)))
)

# The only heavy aggregation in the job.
keys = save_stage(
    usage.groupBy(*USER, "content_id", *CONTENT).agg(
        F.count(F.lit(1)).alias("events"),
        F.min(F.to_date("InteractionDate")).alias("first_seen"),
        F.max(F.to_date("InteractionDate")).alias("last_seen")),
    "keys")

content = save_stage(
    keys.select("content_id", *CONTENT).distinct()
    .withColumn("is_generic", F.col("url_n").rlike(GENERIC_URL_REGEX)),
    "content")

users = save_stage(
    keys.groupBy(*USER).agg(F.min("first_seen").alias("first_seen"),
                            F.max("last_seen").alias("last_seen")),
    "users")

# Entitlements: one clean row per contract + contact + product + plan + dates.
ent = save_stage(
    spark.table(ENT_TBL)
    .filter(F.lower(F.col("DISTRIBUTOR_PLATFORM__C")).like("%platts%"))
    .select(
        norm_id(ENT_CONTRACT_COL).alias("e_contract"),
        F.lower(clean("CONTACT_EMAIL__C")).alias("e_email"),
        norm_key(F.coalesce(
            F.when(clean("NORMALIZED_PRODUCT_KEY") != "", F.col("NORMALIZED_PRODUCT_KEY")),
            F.when(clean("SR_PRODUCT_ENTITLEMENT_NAME__C") != "", F.col("SR_PRODUCT_ENTITLEMENT_NAME__C")),
            F.col("PRODUCT_RATE_PLAN_NAME__C"))).alias("product_key"),
        F.col("SR_PRODUCT_ENTITLEMENT_NAME__C").alias("ent_name"),
        F.col("PRODUCT_RATE_PLAN_NAME__C").alias("plan_name"),
        F.col("Primary_Identifier").cast("string").alias("subscription_no"),
        F.col("STATUS__C").alias("status"),
        F.col("DISTRIBUTOR_PLATFORM__C").alias("platform"),
        F.to_date("START_DATE__C").alias("start_date"),
        F.to_date("END_DATE__C").alias("end_date"))
    .filter(F.col("product_key") != "")
    .distinct(),
    "ent")

lm_raw = spark.table(MAP_TBL)
lm_raw = lm_raw.withColumn("route", F.explode("route")) if dict(lm_raw.dtypes)["route"].startswith("array") else lm_raw
lm_raw = lm_raw.withColumn("product", F.explode_outer("product")) if dict(lm_raw.dtypes)["product"].startswith("array") else lm_raw
xwalk = {" ".join("".join(ch if ch.isalnum() else " " for ch in k.upper()).split()): v
         for k, v in ROUTE_PRODUCT_XWALK.items()}
route_key = norm_key(as_text(lm_raw, "product"))
for k, v in xwalk.items():
    route_key = F.when(norm_key(as_text(lm_raw, "product")) == k, norm_key(F.lit(v))).otherwise(route_key)
route_map = save_stage(
    lm_raw.select(
        norm_url(F.col("route").cast("string")).alias("route_n"),
        route_key.alias("route_product"),
        F.concat_ws(" ", *[as_text(lm_raw, c) for c in ("product", "title", "feature", "serviceline")]).alias("route_text"))
    .filter(F.col("route_n") != "").distinct(),
    "route_map")

# COMMAND ----------
# ----------------------------- 3. DIAGNOSTICS: why was the direct match zero? ---
if RUN_DIAGNOSTICS:
    raw_urls = spark.table(USAGE_TBL).filter(F.col("InteractionDate") >= F.lit(START_DATE).cast("date")) \
        .select(F.upper(F.trim("_URL")).alias("raw")).distinct()
    raw_routes = lm_raw.select(F.upper(F.trim(F.col("route").cast("string"))).alias("raw")).distinct()
    urls = content.select("url_n").distinct()
    print("distinct raw URLs                      :", raw_urls.count())
    print("  equal to a raw route (old logic)     :", raw_urls.join(raw_routes, "raw", "left_semi").count())
    print("distinct normalised URLs               :", urls.count())
    print("  equal to a normalised route          :",
          urls.join(route_map, F.col("url_n") == F.col("route_n"), "left_semi").count())

    rp = route_map.select(F.col("route_product").alias("product_key")).filter("product_key <> ''").distinct()
    missing = rp.join(ent, "product_key", "left_anti")
    print(f"location-map products                  : {rp.count()}, not found in entitlements: {missing.count()}")
    print("Names to add to ROUTE_PRODUCT_XWALK:")
    missing.show(50, False)

    cu = users.select("contract_n").filter("contract_n <> ''").distinct()
    print("distinct usage contracts               :", cu.count())
    for c in ("Primary_Identifier", "SUBSCRIPTION_NUMBER__C", "SR_DEALCONTRACTNUMBER__C"):
        ec = spark.table(ENT_TBL).select(norm_id(c).alias("contract_n")).distinct()
        print(f"  found in {c:<30}:", cu.join(ec, "contract_n", "left_semi").count())
    eu = users.select("email_n").filter("email_n <> ''").distinct()
    print("distinct usage emails                  :", eu.count())
    print("  found in entitlements                :",
          eu.join(ent, F.col("email_n") == F.col("e_email"), "left_semi").count())

# COMMAND ----------
# ------------------------------------------- 4. WHICH PRODUCTS CAN EACH USER USE? ---
# Try contract+email, then email, then contract. Account name is not a join key:
# spelling differences there only lose good matches.
def candidates(who, on, level):
    e_cols = {"contract_n": "e_contract", "email_n": "e_email"}
    drop = [e_cols[c] for c in USER if c not in on]
    e = ent.drop(*drop).distinct()                       # shrink before joining
    cond = [F.col(c) == F.col(e_cols[c]) for c in on] + [F.col(c) != "" for c in on]
    overlap = ((F.col("start_date").isNull() | (F.col("start_date") <= F.col("last_seen"))) &
               (F.col("end_date").isNull() | (F.col("end_date") >= F.col("first_seen"))))
    best = F.struct((F.upper("status") == "ACTIVE").cast("int").alias("active"), "start_date", "end_date",
                    "plan_name", "subscription_no", "status", "platform")
    return (who.join(e, reduce(lambda a, b: a & b, cond)).filter(overlap)
            .groupBy(*USER, "product_key")
            .agg(F.max(best).alias("plan"), F.countDistinct("plan_name").alias("n_plans"))
            .withColumn("candidate_level", F.lit(level)))


c1 = save_stage(candidates(users, USER, "USER"), "cand_user")
rest = users.join(c1, USER, "left_anti")
c2 = save_stage(candidates(rest, ["email_n"], "EMAIL"), "cand_email")
rest = rest.join(c2, USER, "left_anti")
c3 = save_stage(candidates(rest, ["contract_n"], "CONTRACT"), "cand_contract")
user_cand = c1.unionByName(c2).unionByName(c3)

# Users holding the same products share one set_id, so each page is judged once
# per set instead of once per user.
user_sets = save_stage(
    user_cand.groupBy(*USER).agg(
        F.sort_array(F.collect_set("product_key")).alias("products"),
        F.first("candidate_level").alias("candidate_level"))
    .withColumn("n_products", F.size("products"))
    .withColumn("set_id", F.xxhash64(F.concat_ws("\u0001", "products"))),
    "user_sets")

set_content = save_stage(
    keys.select(*USER, "content_id").join(user_sets.select(*USER, "set_id"), USER)
    .select("set_id", "content_id").distinct()
    .join(user_sets.select("set_id", "products").dropDuplicates(["set_id"]), "set_id"),
    "set_content")

# COMMAND ----------
# ------------------------------------------------- 5. ROUTE MATCH ON DISTINCT URLS ---
# Turn each URL into its sub-paths and join by equality; keep the longest hit.
# A one-word route must be at the start, otherwise it would match too loosely.
subpaths = (
    content.select("url_n").distinct().filter("url_n <> ''")
    .withColumn("s", F.expr("slice(split(url_n, '/'), 1, 10)"))
    .withColumn("x", F.explode(F.expr("""
        flatten(transform(sequence(0, size(s) - 1), i ->
            transform(sequence(1, size(s) - i), n ->
                named_struct('p', concat_ws('/', slice(s, i + 1, n)), 'n', n, 'i', i))))""")))
    .select("url_n", F.col("x.p").alias("route_n"), F.col("x.n").alias("n"), F.col("x.i").alias("i"))
    .filter("i = 0 OR n >= 2"))

w = Window.partitionBy("url_n").orderBy(F.desc("n"), "i")
url_route = (
    subpaths.join(F.broadcast(route_map), "route_n")
    .withColumn("rk", F.dense_rank().over(w)).filter("rk = 1")
    .groupBy("url_n").agg(F.collect_set("route_product").alias("route_products"),
                          F.concat_ws(" ", F.collect_set("route_text")).alias("route_text")))

content_feat = save_stage(
    content.join(url_route, "url_n", "left")
    .withColumn("route_products", F.coalesce("route_products", F.array().cast("array<string>")))
    .withColumn("t_route", tokens(F.col("route_text")))
    .withColumn("t_url", tokens(F.col("url_n")))
    .withColumn("t_service", tokens(F.col("service_line_n")))
    .withColumn("t_commodity", tokens(F.col("commodity_n")))
    .withColumn("t_ptype", tokens(F.col("product_type_n")))
    .withColumn("t_content", tokens(F.col("product_content_n")))
    .withColumn("t_location", tokens(F.col("location_n")))
    .withColumn("combo", F.concat_ws("|", "service_line_n", "commodity_n", "product_type_n", "product_content_n")),
    "content_feat")

product_dim = save_stage(
    ent.groupBy("product_key").agg(
        F.concat_ws(" ", F.collect_set("ent_name")).alias("a"),
        F.concat_ws(" ", F.collect_set("plan_name")).alias("b"))
    .select("product_key", tokens(F.concat_ws(" ", "product_key", "a", "b")).alias("t_product")),
    "product_dim")

# COMMAND ----------
# --------------------------------------------- 6. LABELS THAT ARE NOT OUR OWN GUESSES ---
# A user with exactly ONE product shows us which pages go with that product.
# These are better labels than RULE output, which would only teach the model to
# repeat the rules. Splits are by contract: no contract is in two splits.
bucket = F.pmod(F.xxhash64("contract_n"), F.lit(100))
labels = save_stage(
    keys.select(*USER, "content_id")
    .join(user_sets.filter("n_products = 1 AND candidate_level = 'USER'")
          .select(*USER, F.col("products")[0].alias("product_key")), USER)
    .join(content_feat.filter("NOT is_generic").select("content_id", "url_n", "combo"), "content_id")
    .withColumn("split", F.when(bucket < 50, "stats").when(bucket < 75, "train")
                .when(bucket < 88, "val").otherwise("test")),
    "labels")

# Page/product co-occurrence, from the "stats" split only (avoids leakage).
stats = labels.filter("split = 'stats'").select(*USER, "url_n", "combo", "product_key")
n_total = max(stats.select(*USER).distinct().count(), 1)
prior = save_stage(
    stats.groupBy("product_key").agg((F.countDistinct(*USER) / F.lit(n_total)).alias("prior")), "prior")


def cooc(col):
    d = stats.select(*USER, col, "product_key").distinct()
    return (d.groupBy(col, "product_key").agg(F.count(F.lit(1)).alias(f"{col}_np")),
            d.groupBy(col).agg(F.count(F.lit(1)).alias(f"{col}_n")))


cooc_tbl = {}
for c in ("url_n", "combo"):
    a, b = cooc(c)
    cooc_tbl[c] = (save_stage(a, f"cooc_{c}_product"), save_stage(b, f"cooc_{c}"))

FEATURES = ["f_exact", "f_route", "f_service", "f_commodity", "f_ptype", "f_content", "f_location", "f_url",
            "a_url_n", "a_combo", "product_unseen"]


def add_features(pairs):
    """pairs: rows with content_id, product_key (other columns are kept)."""
    d = (pairs.join(content_feat.drop("route_text", "is_generic"), "content_id")
         .join(F.broadcast(product_dim), "product_key")
         .join(F.broadcast(prior), "product_key", "left"))
    d = d.withColumn("f_exact", F.array_contains("route_products", F.col("product_key")).cast("double"))
    for f, t in [("f_route", "t_route"), ("f_service", "t_service"), ("f_commodity", "t_commodity"),
                 ("f_ptype", "t_ptype"), ("f_content", "t_content"), ("f_location", "t_location"), ("f_url", "t_url")]:
        d = d.withColumn(f, share(F.col(t), F.col("t_product")))
    for c, (np_, n_) in cooc_tbl.items():
        a = F.lit(SMOOTHING)
        d = d.join(np_, [c, "product_key"], "left").join(n_, c, "left")
        lift = F.log((F.coalesce(f"{c}_np", F.lit(0)) + a * F.col("prior")) /
                     ((F.coalesce(f"{c}_n", F.lit(0)) + a) * F.col("prior")))
        d = d.withColumn(f"a_{c}", F.coalesce(lift, F.lit(0.0)))
    d = d.withColumn("product_unseen", F.col("prior").isNull().cast("double"))
    d = d.withColumn("rule_score", sum(F.lit(wt) * F.col(f) for f, wt in RULE_WEIGHTS.items()))
    return d.select(*pairs.columns, "rule_score", *FEATURES)


# COMMAND ----------
# ------------------------------------------------ 7. TRAIN, AND EARN THE THRESHOLDS ---
# Wrong products are drawn in proportion to how common they are among users.
pool_rows = [r[0] for r in c1.select("product_key", F.xxhash64(*USER, "product_key").alias("h"))
             .orderBy("h").limit(2000).collect()]
pool = spark.createDataFrame(list(enumerate(pool_rows)), "idx int, product_key string") if pool_rows else None

pos = (labels.select("split", "content_id", F.col("product_key").alias("true_key")).distinct()
       .filter("split <> 'stats'")
       .withColumn("rn", F.row_number().over(
           Window.partitionBy("split").orderBy(F.xxhash64("content_id", "true_key"))))
       .filter(F.col("rn") <= MAX_LABELS).drop("rn"))

model, rule_threshold, ml_threshold = None, None, None

if pool is not None:
    neg = (pos.withColumn("k", F.explode(F.sequence(F.lit(1), F.lit(NEGATIVES))))
           .withColumn("idx", F.pmod(F.xxhash64("content_id", "true_key", "k"), F.lit(len(pool_rows))).cast("int"))
           .join(F.broadcast(pool), "idx").filter("product_key <> true_key")
           .select("split", "content_id", "true_key", "product_key").distinct())
    # In training, skip "wrong" products that other users prove right for the page.
    # In val/test they stay: that makes the measured accuracy stricter.
    known = labels.select("content_id", "product_key").distinct().withColumn("known", F.lit(1))
    neg = (neg.join(known, ["content_id", "product_key"], "left")
           .filter("split <> 'train' OR known IS NULL").drop("known"))
    pairs = (pos.withColumn("product_key", F.col("true_key")).select(*neg.columns).unionByName(neg)
             .withColumn("label", (F.col("product_key") == F.col("true_key")).cast("double")))
    examples = save_stage(add_features(pairs), "examples")

    n_lab = {(r["split"], r["label"]): r["count"] for r in examples.groupBy("split", "label").count().collect()}
    print("examples per split/label:", n_lab)
    if n_lab.get(("train", 1.0), 0) >= MIN_SUPPORT and n_lab.get(("train", 0.0), 0) >= MIN_SUPPORT:
        model = Pipeline(stages=[
            VectorAssembler(inputCols=FEATURES, outputCol="features"),
            GBTClassifier(labelCol="label", featuresCol="features", maxIter=40, maxDepth=4,
                          subsamplingRate=0.8, seed=7)]).fit(examples.filter("split = 'train'"))


def add_probability(df):
    if model is None:
        return df.withColumn("p", F.lit(0.0))
    return model.transform(df).withColumn("p", vector_to_array("probability")[1]) \
        .drop("features", "rawPrediction", "probability", "prediction")


def rank_products(df, group):
    """One row per group: best product by model and by rule, with the runner-up."""
    g = df.groupBy(*group).agg(
        F.sort_array(F.collect_list(F.struct("p", "rule_score", "product_key")), False).alias("m"),
        F.sort_array(F.collect_list(F.struct("rule_score", "p", "product_key")), False).alias("r"),
        F.collect_set(F.when(F.col("f_exact") == 1, F.col("product_key"))).alias("exact"),
        F.sum("p").alias("p_sum"))
    second = F.when(F.size("r") > 1, F.element_at("r", 2)["rule_score"]).otherwise(F.lit(0.0))
    return (g.withColumn("ml_key", F.element_at("m", 1)["product_key"])
            .withColumn("ml_conf", F.when(F.col("p_sum") > 0, F.element_at("m", 1)["p"] / F.col("p_sum")).otherwise(F.lit(0.0)))
            .withColumn("rule_key", F.element_at("r", 1)["product_key"])
            .withColumn("rule_top", F.element_at("r", 1)["rule_score"])
            .withColumn("rule_margin", F.col("rule_top") - second)
            .drop("m", "r", "p_sum"))


def pick_threshold(df, score, correct):
    """Lowest score at which everything above it still meets TARGET_PRECISION."""
    rows = (df.groupBy(F.floor(F.col(score) * 100).alias("b"))
            .agg(F.count(F.lit(1)).alias("n"), F.sum(correct.cast("int")).alias("ok"))
            .orderBy(F.desc("b")).collect())
    n = ok = 0
    best = None
    for r in rows:
        n, ok = n + r["n"], ok + r["ok"]
        if n >= MIN_SUPPORT and ok / n >= TARGET_PRECISION:
            best = r["b"] / 100
    return best


def report(name, df, correct):
    n, ok = df.agg(F.count(F.lit(1)), F.sum(correct.cast("int"))).first()
    print(f"  {name:<34} answered {n:>8}   correct {100 * (ok or 0) / n if n else 0:5.1f}%")


if pool is not None:
    ranked = save_stage(
        rank_products(add_probability(examples.filter("split IN ('val', 'test')")),
                      ["split", "content_id", "true_key"]), "holdout_ranked")
    val, test = ranked.filter("split = 'val'"), ranked.filter("split = 'test'")
    rule_ok, ml_ok = F.col("rule_key") == F.col("true_key"), F.col("ml_key") == F.col("true_key")
    rule_threshold = pick_threshold(val.filter(F.col("rule_margin") >= RULE_MIN_MARGIN), "rule_top", rule_ok)
    ml_threshold = pick_threshold(val, "ml_conf", ml_ok) if model is not None else None

    print(f"rule_threshold={rule_threshold}  ml_threshold={ml_threshold}   (None = tier switched off)")
    print("Held-out contracts (single-product users, simulated choice of products):")
    report("rule, always answering", test, rule_ok)
    report("model, always answering", test, ml_ok)
    if rule_threshold is not None:
        report("rule, above threshold", test.filter((F.col("rule_margin") >= RULE_MIN_MARGIN) &
                                                    (F.col("rule_top") >= rule_threshold)), rule_ok)
    if ml_threshold is not None:
        report("model, above threshold", test.filter(F.col("ml_conf") >= ml_threshold), ml_ok)

# COMMAND ----------
# ----------------------------------------- 8. RESOLVE EACH (ENTITLEMENT SET, PAGE) ---
set_pairs = set_content.select("set_id", "content_id", F.explode("products").alias("product_key"))

# A page/product score does not depend on the user, so score each pair once.
pair_scores = save_stage(
    add_probability(add_features(set_pairs.select("content_id", "product_key").distinct()))
    .select("content_id", "product_key", "p", "rule_score", "f_exact"),
    "pair_scores")

ranked_sets = (
    rank_products(set_pairs.join(pair_scores, ["content_id", "product_key"]), ["set_id", "content_id"])
    .join(set_content.select("set_id", "content_id", F.size("products").alias("n_products")), ["set_id", "content_id"])
    .join(content.select("content_id", "is_generic"), "content_id"))

rule_hit = F.lit(False) if rule_threshold is None else (
    (F.col("rule_top") >= rule_threshold) & (F.col("rule_margin") >= RULE_MIN_MARGIN))
ml_hit = F.lit(False) if ml_threshold is None else (F.col("ml_conf") >= ml_threshold)

set_resolution = save_stage(
    ranked_sets
    .withColumn("match_method",
                F.when(F.size("exact") == 1, "DIRECT")
                .when(F.col("is_generic"), "GENERIC_PAGE")
                .when(F.col("n_products") == 1, "SINGLE_ENTITLEMENT")
                .when(rule_hit, "RULE")
                .when(ml_hit, "ML")
                .otherwise("ML_LOW_CONFIDENCE"))
    .withColumn("best_guess_product",
                F.when(F.col("match_method") == "DIRECT", F.col("exact")[0])
                .when(F.col("match_method") == "GENERIC_PAGE", F.lit(None).cast("string"))
                .when((F.col("match_method") == "RULE") | F.lit(model is None), F.col("rule_key"))
                .otherwise(F.col("ml_key")))
    .withColumn("model_confidence",
                F.when(F.col("match_method").isin("ML", "ML_LOW_CONFIDENCE"), F.round("ml_conf", 4)))
    .select("set_id", "content_id", "match_method", "best_guess_product", "model_confidence", "n_products"),
    "set_resolution")

# COMMAND ----------
# -------------------------------------------------- 9. JOIN BACK TO ALL USAGE, ONCE ---
assigned = ~F.col("match_method").isin("ML_LOW_CONFIDENCE", "GENERIC_PAGE", "NO_ENTITLEMENT")
only = lambda c: F.when(assigned, c)

resolution = save_stage(
    keys.select(*USER, "content_id")
    .join(user_sets.select(*USER, "set_id", "candidate_level"), USER, "left")
    .join(set_resolution, ["set_id", "content_id"], "left")
    .join(user_cand.select(*USER, F.col("product_key").alias("best_guess_product"), "plan", "n_plans"),
          [*USER, "best_guess_product"], "left")
    .withColumn("match_method", F.coalesce("match_method", F.lit("NO_ENTITLEMENT")))
    .select(
        *USER, "content_id", "match_method", "candidate_level", "n_products", "model_confidence", "best_guess_product",
        only(F.col("best_guess_product")).alias("RESOLVED_PRODUCT_KEY"),
        only(F.col("plan.subscription_no")).alias("SUBSCRIPTION_NO"),
        only(F.col("plan.plan_name")).alias("PRODUCT_RATE_PLAN_NAME__C"),
        only(F.col("n_plans")).alias("n_plans_for_product"),      # >1: plan is latest active, not proven
        only(F.col("plan.start_date")).alias("START_DATE__C"),
        only(F.col("plan.end_date")).alias("END_DATE__C"),
        only(F.col("plan.status")).alias("STATUS__C"),
        only(F.col("plan.platform")).alias("DISTRIBUTOR_PLATFORM__C")),
    "resolution")

final = save_stage(
    usage.drop(*CONTENT).join(resolution, [*USER, "content_id"], "left").drop(*USER),
    "usage_with_entitlement")

# COMMAND ----------
# --------------------------------------------------------------------- 10. CHECKS ---
n_in, n_out = keys.agg(F.sum("events")).first()[0], final.count()
assert n_in == n_out, f"row count changed: {n_in} usage rows in, {n_out} out"
print(f"rows in = rows out = {n_out}")

final.groupBy("match_method", "candidate_level").agg(
    F.count(F.lit(1)).alias("events"),
    F.round(100 * F.count(F.lit(1)) / F.lit(n_out), 1).alias("pct")).orderBy(F.desc("events")).show(50, False)

# Most-used pages still unresolved: label these by hand first.
(final.filter("match_method = 'ML_LOW_CONFIDENCE'")
 .groupBy("content_id").agg(F.count(F.lit(1)).alias("events"))
 .join(content, "content_id").orderBy(F.desc("events"))
 .select("events", "url_n", "service_line_n", "commodity_n", "product_type_n").show(30, False))

# Optional, after the first good run (speeds up reads by contract / user):
# spark.sql(f"OPTIMIZE {DB}.{PREFIX}usage_with_entitlement ZORDER BY (contractnumber, user_email)")
