# ===========================================
# NMF with Automatic Rank Selection and Consensus Matrix
# ===========================================

# --- Load libraries ---
library(NMF)
library(pheatmap)

# --- 1. Load Wine dataset ---
wine_url <- "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data"
wine <- read.csv(wine_url, header = FALSE)

# Assign column names
colnames(wine) <- c("Class",
                    "Alcohol", "Malic_acid", "Ash", "Alcalinity_of_ash", "Magnesium",
                    "Total_phenols", "Flavanoids", "Nonflavanoid_phenols",
                    "Proanthocyanins", "Color_intensity", "Hue",
                    "OD280_OD315", "Proline")

# Separate features
wine_features <- as.matrix(wine[, -1])

# --- 2. Ensure all features are non-negative ---
min_val <- min(wine_features)
if(min_val < 0){
  wine_features <- wine_features - min_val
}

# --- 3. Estimate the best rank automatically ---
rank_est <- nmfEstimateRank(
  wine_features,
  range = 2:15,        # test ranks 2 to 15
  method = "brunet",
  nrun = 10,
  seed = 123
)
plot(rank_est, main = "NMF Rank Estimation")

# Pick the best rank based on minimum RSS
rss_values <- rank_est$measures[,"rss"]
best_rank <- rank_est$measures$rank[which.min(rss_values)]
cat("Suggested best rank:", best_rank, "\n")

# --- 4. Run NMF with best rank ---
nmf_res <- nmf(wine_features, rank = best_rank, method = "brunet", nrun = 30, seed = 123)

# --- 5. Extract consensus matrix (soft clustering) ---
consensus_mat <- consensus(nmf_res)

# --- 6. Visualize consensus matrix ---
pheatmap(consensus_mat,
         cluster_rows = TRUE,
         cluster_cols = TRUE,
         main = paste("Consensus Matrix (Rank =", best_rank, ")"),
         show_rownames = FALSE,
         show_colnames = FALSE)
