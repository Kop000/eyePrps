import random
from typing import Callable, Collection, Dict, Iterator, List, Tuple, Type
from sklearn.model_selection import StratifiedKFold, KFold
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from math import ceil
from logger_config import logger
from target_labels import build_subject_median_split
import constants as const
config = const.Config()
from pathlib import Path
import os

class WordVectorModel:
    def train(self, data: pd.DataFrame, stimuli: Dict[int, List[str]]):
        pass

    def get_word_vectors(self, words: List[str]) -> List[torch.Tensor]:
        raise NotImplementedError()

    def dimensions(self) -> int:
        raise NotImplementedError()


class NoWordVectors(WordVectorModel):
    def get_word_vectors(self, words: List[str]) -> List[torch.Tensor]:
        return [torch.tensor([]) for word in words]

    def dimensions(self) -> int:
        return 0


class BertWordVectors(WordVectorModel):
    def __init__(self, cache_file="./data/bert_cache.txt"):
        import bert
        import pickle
        import os
        
        self._bert = bert
        self.cache_file = cache_file
        self.cache = {}
        
        # Load cache file if available.
        if cache_file and os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    self.cache = pickle.load(f)
                logger.info(f"Loaded BERT cache from {cache_file}")
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
                self.cache = {}

    def get_word_vectors(self, words: List[str]) -> List[torch.Tensor]:
        sentence = " ".join(words)
        
        # Return cached vectors when possible.
        if sentence in self.cache:
            return self.cache[sentence]
        
        # Compute BERT vectors for each token.
        vectors = [self._bert.get_word_vector(sentence, i) for i, word in enumerate(words)]
        
        # Save to in-memory cache.
        self.cache[sentence] = vectors
        
        # Persist cache to disk when cache file is configured.
        if self.cache_file:
            self._save_cache()
        
        return vectors
    
    def _save_cache(self):
        try:
            import pickle
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.cache, f)
            logger.debug(f"Saved BERT cache to {self.cache_file}")
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")

    def dimensions(self) -> int:
        return 768


class BertMeandiffWordVectors(WordVectorModel):
    def __init__(self, **kwargs):
        import meandiff

        self._meandiff = meandiff
        self._bert = BertWordVectors()
        self._encoder_kwargs = kwargs

    def train(self, data: pd.DataFrame, stimuli: Dict[int, List[str]]):
        self._encoder = self._meandiff.train_encoder(
            data, stimuli, **self._encoder_kwargs
        )

    def get_word_vectors(self, words: List[str]) -> List[torch.Tensor]:
        bert_vectors = self._bert.get_word_vectors(words)
        return [self._encoder.encode(vector).detach() for vector in bert_vectors]

    def dimensions(self) -> int:
        return self._encoder.encoding_size


class BertPCAWordVectors(WordVectorModel):
    def __init__(self, num_components: int = 20, **kwargs):
        from sklearn.decomposition import PCA

        self._bert = BertWordVectors()
        self._pca = PCA(num_components, **kwargs)

    def train(self, data: pd.DataFrame, stimuli: Dict[int, List[str]]):
        bert_vectors = []
        for sn in stimuli:
            bert_vectors.extend(self._bert.get_word_vectors(stimuli[sn]))
        X = torch.stack(bert_vectors)
        logger.info("Training PCA...")
        self._pca.fit(X)

    def get_word_vectors(self, words: List[str]) -> List[torch.Tensor]:
        bert_vectors = torch.stack(self._bert.get_word_vectors(words))
        reduced_vectors = torch.from_numpy(self._pca.transform(bert_vectors)).float()
        return list(reduced_vectors)

    def dimensions(self) -> int:
        return self._pca.n_components


LinguisticFeature = Callable[[Tuple[str]], Tuple[torch.Tensor]]


class LingFeatWordVectors(WordVectorModel):
    def __init__(self, features: List[LinguisticFeature] = None):
        import ling, surprisal

        self._ling = ling
        self._surprisal = surprisal
        if features is not None:
            self.features = features
        else:
            self.features = [
                surprisal.surprisal,
                ling.pos,
                ling.dep,
                ling.depth,
                ling.character_frequency,
                ling.word_frequency,
            ]

        dummy_word = "dummy"
        self._dimensions = len(self.get_word_vectors([dummy_word])[0])

    def get_word_vectors(self, words: List[str]) -> List[torch.Tensor]:
        words = tuple(words)
        values = [feature(words) for feature in self.features]
        return [torch.cat(v) for v in zip(*values)]

    def dimensions(self) -> int:
        return self._dimensions


def apply_standardization(x, m, sd):
    nonzero_sd = sd.clone()
    nonzero_sd[sd == 0] = 1
    res = (x.unsqueeze(1) - m.unsqueeze(0)) / nonzero_sd.unsqueeze(0)
    res = res.squeeze(1)
    return res


class EyetrackingDataPreprocessor:
    def __init__(
        self,
        features: Collection[str],
        *,
        word_vector_type: Type[WordVectorModel] = NoWordVectors,
        word_vector_kwargs: dict = None,
        preprocessing: Dict[str, Callable] = None,
        num_folds: int = 10,
        test: bool = False,
        run: int = 0,
    ):
        # Build selected columns for input loading.
        # if config.feature_level == "word":
        usecols = config.features + config.sti_features + [config.label, config.rawlabel]
        # Sentence-level alternative kept for reference.
        # else:
        #     usecols=[
        #         "subj", "text_id", "sn", 
        #         "TRIAL_DWELL_TIME", "TRIAL_FIXATION_COUNT", "TRIAL_IA_COUNT",
        #         "TRIAL_INDEX", "Skip_Count", "Count_Regress_Out",
        #         "group1"
        #     ]
        # Read dataset based on current L1/L2 switches.
        if config.L1:
            rawdata = pd.read_excel("./data/L1/eyetracking.xlsx", sheet_name="eyetracking", usecols=usecols)
        elif config.L2:
            rawdata = pd.read_excel("./data/L2/L2_Adult_eyetracking_split.xlsx", sheet_name="Sheet1", usecols=usecols)
        else:
            rawdata1 = pd.read_excel("./data/L1/eyetracking.xlsx", sheet_name="eyetracking", usecols=usecols)
            rawdata2 = pd.read_excel("./data/L2/L2_Adult_eyetracking_split.xlsx", sheet_name="Sheet1", usecols=usecols)
        # Merge L1 and L2 raw data when both are enabled.
            rawdata = pd.concat([rawdata1, rawdata2], ignore_index=True)
        
        rawdata = rawdata.dropna(subset=[config.rawlabel])
        # logger.info(f"rawdata columns: {rawdata.columns}")
        self._test = test
        self._run = run
        self._features = self._select_training_features()
        self._outlier_bounds_cache = {}
        self._active_outlier_reference_folds = None
        data = self._clean_data(rawdata, self._run)

        stimuli_data = pd.read_excel("./data/stimuli_info.xlsx", index_col=None)
        stimuli_data.columns = stimuli_data.columns.str.lower()
        stimuli_data = stimuli_data.astype({"wn": int, "sn": int, "text_id": int, "item": str})
            
        self._stimuli = {}
        for text_id in stimuli_data["text_id"].unique():
            self._stimuli[text_id] = {}
            text_data = stimuli_data[stimuli_data["text_id"] == text_id]
            for sn in text_data["sn"].unique():
                sn_data = text_data[text_data["sn"] == sn].sort_values("wn")
                self._stimuli[text_id][sn] = list(sn_data["item"])
            

        self._word_vector_type = word_vector_type
        self._word_vector_kwargs = word_vector_kwargs or {}

        # self._features = features
        if preprocessing is None:
            preprocessing = {}

        self._data = pd.DataFrame()
        self._data["text_id"] = data["text_id"].astype(int)
        self._data["sn"] = data["sn"].astype(int)
        self._data["subj"] = data["subj"].astype(int)
        
        if config.feature_level == "word":
            self._data["wn"] = data["wn"].astype(int)

        self._data[config.label] = data[config.label].astype(int)

        for feature in self._features:
            preprocess = preprocessing.get(feature, lambda x: x)
            self._data[feature] = data[feature].apply(preprocess)
        logger.debug(f"still have na: {self._data.isna().sum()}")

        # Distribute subjects across stratified folds
        self._num_folds = num_folds
        self._folds = [[] for _ in range(num_folds)]
        if config.mission == "classification":
            logger.debug(self._data[config.label].value_counts())
            subject_label_counts = (
                self._data.groupby(["subj", config.label])
                .size()
                .reset_index(name="count")
                .sort_values(["subj", "count", config.label], ascending=[True, False, True])
            )
            subject_labels = (
                subject_label_counts.drop_duplicates(subset=["subj"])
                .rename(columns={config.label: "subject_label"})
            )
            ambiguous_subjects = (
                self._data.groupby("subj")[config.label].nunique().loc[lambda s: s > 1]
            )
            if not ambiguous_subjects.empty:
                logger.warning(
                    "Found subjects with multiple labels; using majority subject label for stratified folds: "
                    f"{ambiguous_subjects.to_dict()}"
                )

            unique_labels = sorted(subject_labels["subject_label"].unique())
            logger.info(f"Observed subject-level class labels: {unique_labels}")

            group_subjects = {
                group: subject_labels.loc[
                    subject_labels["subject_label"] == group, "subj"
                ].astype(int).tolist()
                for group in unique_labels
            }

            for group, subjects in group_subjects.items():
                random.shuffle(subjects)
                logger.info(f"Subject label {group} count: {len(subjects)}")
        else:
            logger.debug(self._data[config.label].value_counts())
            num_bins = 5
            self._data["label_bins"] = pd.qcut(self._data[config.label], q=num_bins, labels=False, duplicates="drop")

            group_subjects = {
                group: self._data[self._data["label_bins"] == group]["subj"].unique()
                for group in range(num_bins)
            }
        self._folds = self.stratified_fold_assignment(group_subjects, num_folds)
        self._subjects = self._data['subj'].unique()

        for i, fold in enumerate(self._folds):
            logger.info(f"Fold {i}: {fold}")
        for fold in self._folds:
            random.shuffle(fold)
            for fold in self._folds:
                random.shuffle(fold)
        for column in self._data.columns:
            value_counts = self._data[column].value_counts()
            logger.info(f"Column '{column}' value counts:\n{value_counts}")

    def _process_l2_data(self, sacc_file):
        """Process L2 data, including LHQ merge and analysis."""
        LHQ = pd.read_excel("./data/L2/L2_Adults_LHQ.xlsx", usecols="b,c,d,ag:ak", engine='openpyxl')
        def _normalize_openneuro_id(col: pd.Series) -> pd.Series:
            normalized = col.astype(str).str.strip()
            # Excel may format integer IDs as strings like "12.0"; normalize to "12".
            normalized = normalized.str.replace(r"\.0+$", "", regex=True)
            return normalized.replace({"": np.nan, "nan": np.nan, "None": np.nan})
        # merge additional labels from prebuilt label table
        label_path = Path("/data/home/ylin/eyetracking/data/L2/lhq_labels.csv")
        if label_path.exists() and "OpenNeuroID" in LHQ.columns:
            extra_labels = pd.read_csv(label_path, dtype=str)
            LHQ["_openneuro_key"] = _normalize_openneuro_id(LHQ["OpenNeuroID"])
            extra_labels["_openneuro_key"] = _normalize_openneuro_id(extra_labels["OpenNeuroID"])
            lHQ_rows_before_merge = len(LHQ)
            lHQ_unique_keys = LHQ["_openneuro_key"].notna().sum()
            extra_unique_keys = extra_labels["_openneuro_key"].dropna().nunique()
            LHQ = LHQ.merge(
                extra_labels.drop(columns=["OpenNeuroID"], errors="ignore"),
                on="_openneuro_key",
                how="left",
            )
            matched_rows = (
                LHQ["_openneuro_key"].notna()
                & LHQ["_openneuro_key"].isin(extra_labels["_openneuro_key"])
            ).sum()
            match_rate = (matched_rows / lHQ_rows_before_merge) if lHQ_rows_before_merge else 0.0
            logger.info(
                f"LHQ label merge stats: rows={lHQ_rows_before_merge}, "
                f"valid_keys={lHQ_unique_keys}, label_keys={extra_unique_keys}, "
                f"matched_rows={matched_rows}, match_rate={match_rate:.2%}"
            )
            LHQ = LHQ.drop(columns=["_openneuro_key"], errors="ignore")
        LHQ = LHQ.rename(columns={"OpenNeuroID": "subj"})
        LHQ["subj"] = pd.to_numeric(LHQ["subj"], errors="coerce")
        LHQ = LHQ.dropna(subset=["subj"])
        LHQ["subj"] = LHQ["subj"].astype(int) + 52
        if "2. Sex" in LHQ.columns:
            LHQ["2. Sex"] = LHQ["2. Sex"].map({"M": 1, "F": 2})
            LHQ = LHQ.rename(columns={"2. Sex": "gender"})
            
        lang_col = config.langcol
        if lang_col == config.gsrt_median_label:
            # Build the target from the continuous GSRT value carried by the
            # eye-tracking workbook. Do this before the LHQ merge because
            # historical lhq_labels.csv files may contain a binary column
            # named "GSRT Quotient" rather than the original continuous score.
            sacc_file, gsrt_threshold, gsrt_subject_table = build_subject_median_split(
                sacc_file,
                score_col=config.rawlabel,
                label_col=lang_col,
            )
            config.gsrt_median_threshold = gsrt_threshold
            config.gsrt_median_subject_count = len(gsrt_subject_table)
            # Prevent an optional precomputed column from creating _x/_y
            # suffixes and overriding the target defined above.
            LHQ = LHQ.drop(columns=[lang_col], errors="ignore")
        if lang_col in LHQ.columns:
            LHQ[lang_col] = LHQ[lang_col].map(
                lambda x: 1 if (isinstance(x, str) and "Chinese" in x) else
                        (2 if (isinstance(x, str) and "English" in x) else x)
            )
            # fill missing label using fixed 11.1 language (if available)
            if "lang11_label_fixed" in LHQ.columns:
                LHQ[lang_col] = LHQ[lang_col].fillna(LHQ["lang11_label_fixed"])
            logger.info(f"merge LHQ: {LHQ.shape}")
        lhq_cols = LHQ.columns[4:8]         
        # LHQ['lang1sum'] = LHQ[lhq_cols].sum(axis=1, skipna=False)
        config.label = lang_col
        # log subject counts in the two predefined groups
        group1_mask = (sacc_file['subj'] >= 53) & (sacc_file['subj'] <= 80)
        group2_mask = (sacc_file['subj'] >= 81) & (sacc_file['subj'] <= 108)
        logger.info(f"Group 1 (subj 53-80) unique subjects: {sacc_file.loc[group1_mask, 'subj'].nunique()}")
        logger.info(f"Group 2 (subj 81-108) unique subjects: {sacc_file.loc[group2_mask, 'subj'].nunique()}")
        sacc_file = pd.merge(sacc_file, LHQ, on="subj", how="left")
        
        # Run optional L2 statistical analysis.
        if config.l2statistic:
            self._perform_l2_statistical_analysis(sacc_file, LHQ, lang_col)
        
        # strict cleaning
        if config.strict_clean and lang_col == config.gsrt_median_label:
            logger.warning(
                "strict_clean is a language-dominance filter and is not applicable to "
                "the GSRT median-split target; skipping it"
            )
        elif config.strict_clean:
            mask_to_drop = (
                ((sacc_file['subj'] >= 53) & (sacc_file['subj'] <= 80) & (sacc_file[lang_col] == 1)) |
                ((sacc_file['subj'] >= 81) & (sacc_file['subj'] <= 108) & (sacc_file[lang_col] == 2))
            )
            sacc_file = sacc_file[~mask_to_drop]

            # log remaining subjects
            remaining_subj = sorted(sacc_file['subj'].unique())
            logger.info(f"Remaining subjects after strict_clean: {remaining_subj}")
            logger.info(f"Remaining subject count after strict_clean: {len(remaining_subj)}")
        
        logger.info(f"merge LHQ: {sacc_file.shape}")
        required_cols = ["text_id", lang_col] #"lang1sum"
        before_dropna_rows = len(sacc_file)
        before_dropna_subj = set(sacc_file["subj"].dropna().unique())
        na_counts = sacc_file[required_cols].isna().sum()
        logger.info(
            "LHQ dropna diagnostics before filtering: "
            f"rows={before_dropna_rows}, subjects={len(before_dropna_subj)}, "
            f"missing_text_id={int(na_counts['text_id'])}, "
            # f"missing_lang1sum={int(na_counts['lang1sum'])}, "
            f"missing_{lang_col}={int(na_counts[lang_col])}"
        )
        sacc_file = sacc_file.dropna(subset=required_cols)
        after_dropna_subj = set(sacc_file["subj"].dropna().unique())
        dropped_subj = sorted(before_dropna_subj - after_dropna_subj)
        if dropped_subj:
            logger.warning(f"Subjects fully removed by LHQ dropna ({len(dropped_subj)}): {dropped_subj}")
        logger.info(f"LHQ dropna result: rows={len(sacc_file)}, subjects={len(after_dropna_subj)}")
        
        return sacc_file

    def _perform_l2_statistical_analysis(self, sacc_file, LHQ, lang_col):
        """Run L2 statistical analysis."""
        from scipy import stats

        sacc_file = sacc_file.dropna(subset=[lang_col])
        lhq_cols = LHQ.columns[4:8].tolist()
        group1_subj = set(range(53, 81))
        group2_subj = set(range(81, 109))

        def _summarize_pair(file_obj, section_title, g1_df, g2_df):
            file_obj.write(f"\n{section_title}\n")
            file_obj.write("-" * 70 + "\n")
            for col in lhq_cols:
                g1_vals = pd.to_numeric(g1_df[col], errors="coerce").dropna()
                g2_vals = pd.to_numeric(g2_df[col], errors="coerce").dropna()
                if len(g1_vals) == 0 or len(g2_vals) == 0:
                    file_obj.write(f"{col}: insufficient data (g1={len(g1_vals)}, g2={len(g2_vals)})\n")
                    continue
                stat, p = stats.ttest_ind(g1_vals, g2_vals, equal_var=False)
                stars = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
                file_obj.write(
                    f"{col}: g1(n={len(g1_vals)}) mean={g1_vals.mean():.4f} std={g1_vals.std():.4f}, "
                    f"g2(n={len(g2_vals)}) mean={g2_vals.mean():.4f} std={g2_vals.std():.4f}, "
                    f"t={stat:.4f}, p={p:.6f} {stars}\n"
                )

        group1_lhq = LHQ[LHQ["subj"].isin(group1_subj)]
        group2_lhq = LHQ[LHQ["subj"].isin(group2_subj)]

        with open("./data/lhq/lhq_group_comparison.txt", "w", encoding="utf-8") as f:
            f.write("LHQ Group Comparison Report\n")
            f.write("=" * 70 + "\n")
            f.write(f"Columns analyzed: {', '.join(lhq_cols)}\n")

            f.write("\nOverall column summary\n")
            f.write("-" * 70 + "\n")
            for col in lhq_cols:
                all_vals = pd.to_numeric(LHQ[col], errors="coerce").dropna()
                if len(all_vals) == 0:
                    f.write(f"{col}: no valid values\n")
                    continue
                f.write(
                    f"{col}: n={len(all_vals)}, mean={all_vals.mean():.4f}, std={all_vals.std():.4f}, "
                    f"median={all_vals.median():.4f}, min={all_vals.min():.4f}, max={all_vals.max():.4f}\n"
                )

            _summarize_pair(f, "Before strict_clean: group comparison", group1_lhq, group2_lhq)

            mask_to_drop = (
                ((sacc_file["subj"] >= 53) & (sacc_file["subj"] <= 80) & (sacc_file[lang_col] == 1))
                | ((sacc_file["subj"] >= 81) & (sacc_file["subj"] <= 108) & (sacc_file[lang_col] == 2))
            )
            dropped_subj = set(sacc_file[mask_to_drop]["subj"].unique())
            logger.info(f"Subjects marked by strict_clean: {sorted(dropped_subj)}")

            clean_data = sacc_file[~mask_to_drop]
            remaining_subj = set(clean_data["subj"].unique())
            group1_clean = remaining_subj & group1_subj
            group2_clean = remaining_subj & group2_subj
            group1_lhq_clean = LHQ[LHQ["subj"].isin(group1_clean)]
            group2_lhq_clean = LHQ[LHQ["subj"].isin(group2_clean)]
            f.write(
                f"\nstrict_clean summary: dropped_subjects={len(dropped_subj)}, "
                f"remaining_g1={len(group1_clean)}, remaining_g2={len(group2_clean)}\n"
            )
            _summarize_pair(f, "After strict_clean: group comparison", group1_lhq_clean, group2_lhq_clean)

            group1_dropped = dropped_subj & group1_subj
            group2_dropped = dropped_subj & group2_subj
            if group1_dropped or group2_dropped:
                group1_lhq_dropped = LHQ[LHQ["subj"].isin(group1_dropped)]
                group2_lhq_dropped = LHQ[LHQ["subj"].isin(group2_dropped)]
                _summarize_pair(
                    f,
                    "Dropped-subject subset comparison",
                    group1_lhq_dropped,
                    group2_lhq_dropped,
                )
            else:
                f.write("\nDropped-subject subset comparison: no dropped subjects to analyze.\n")


    def _select_training_features(self):
        # Keep stimulus identifiers in the loaded dataframe for grouping/sequence assembly,
        # but do not feed them to the model as learnable features.
        if config.L1 and config.demo:
            base_features = config.features + config.L1plusdemo
            return base_features + self._get_missing_indicator_features(base_features)
        if config.L2 and config.LHQ:
            base_features = config.features + config.L2changelable
            return base_features + self._get_missing_indicator_features(base_features)
        base_features = config.features
        return base_features + self._get_missing_indicator_features(base_features)

    def _get_fill_values(self):
        base_fill = {
            "TRIAL_DWELL_TIME": 0,
            "TRIAL_FIXATION_COUNT": 0,
            "TRIAL_IA_COUNT": 0,
            "Skip_Count": 0,
            "Count_Regress_Out": 0,
            "group1": 0,
        }
        if config.feature_level != "word":
            return base_fill

        word_only_fill = {
            "IA_FIRST_FIXATION_DURATION": 0,
            "IA_FIRST_FIXATION_TIME": 0,
            "IA_SECOND_FIXATION_TIME": 0,
            "IA_SECOND_FIXATION_DURATION": 0,
            # "IA_THIRD_FIXATION_DURATION": 0,
            # "IA_THIRD_FIXATION_TIME": 0,
            "IA_REGRESSION_IN_COUNT": 0,
            "IA_REGRESSION_OUT_COUNT": 0,
            "IA_REGRESSION_PATH_DURATION": 0,
        }
        return {**word_only_fill, **base_fill}

    def _get_missing_indicator_features(self, base_features: Collection[str]) -> List[str]:
        """Add binary flags for eyetracking features whose raw values were missing."""
        fillable_features = self._get_fill_values()
        return [
            f"{feature}_missing"
            for feature in base_features
            if feature in fillable_features and feature in config.features
        ]

    def _normalize_classification_labels(self, sacc_file: pd.DataFrame) -> pd.DataFrame:
        label_series = sacc_file[config.label]
        if label_series.dtype == "object":
            normalized = label_series.astype(str).str.strip()
            lower = normalized.str.lower()
            str_map = {
                "chinese": 1,
                "english": 2,
                "m": 1,
                "f": 2,
            }
            mapped = lower.map(str_map)
            numeric = pd.to_numeric(normalized, errors="coerce")
            label_series = mapped.fillna(numeric)
        else:
            label_series = pd.to_numeric(label_series, errors="coerce")

        invalid_label_rows = label_series.isna().sum()
        if invalid_label_rows > 0:
            logger.warning(
                f"Dropping {invalid_label_rows} rows with non-numeric labels in column '{config.label}'"
            )
            sacc_file = sacc_file[label_series.notna()].copy()
            label_series = label_series[label_series.notna()]

        label_series = label_series.astype(int)
        unique_labels = sorted(label_series.unique().tolist())
        min_label = min(unique_labels)

        if min_label >= 1:
            # Common case: labels are 1..K, shift to 0..K-1.
            label_series = label_series - 1
        elif min_label == 0:
            # Already zero-based, keep as-is.
            pass
        else:
            # Fallback: remap arbitrary/negative labels to contiguous 0..K-1.
            label_map = {lab: idx for idx, lab in enumerate(unique_labels)}
            logger.warning(
                f"Remapping non-standard labels in '{config.label}': {label_map}"
            )
            label_series = label_series.map(label_map).astype(int)

        sacc_file[config.label] = label_series
        assert sacc_file[config.label].min() >= 0, "Invalid group labels: negative values found"
        return sacc_file

    def _fill_missing_values(self, sacc_file: pd.DataFrame, variables_to_fill: Dict[str, int]) -> pd.DataFrame:
        for feature, fill_value in variables_to_fill.items():
            if feature not in sacc_file.columns:
                continue
            missing_mask = sacc_file[feature].isna() | (sacc_file[feature] == ".")
            indicator_col = f"{feature}_missing"
            if indicator_col in self._features:
                sacc_file[indicator_col] = missing_mask.astype(int)
            if missing_mask.any():
                sacc_file.loc[missing_mask, feature] = fill_value
                logger.info(
                    f"Filled {int(missing_mask.sum())} missing values in {feature} with {fill_value}"
                )
            sacc_file[feature] = pd.to_numeric(sacc_file[feature], errors="coerce").fillna(fill_value)
        return sacc_file

    def _remove_outliers(self, sacc_file: pd.DataFrame, variables_to_fill: Dict[str, int]) -> pd.DataFrame:
        before_outlier_removal = len(sacc_file)
        for feature, fill_value in variables_to_fill.items():
            if feature not in sacc_file.columns:
                continue

            indicator_col = f"{feature}_missing"
            if indicator_col in sacc_file.columns:
                non_missing_data = sacc_file[sacc_file[indicator_col] == 0]
            else:
                non_missing_data = sacc_file[sacc_file[feature] != fill_value]
            if len(non_missing_data) == 0:
                logger.info(f"Feature {feature}: all values are missing; skipping outlier detection")
                continue

            if "DURATION" in feature or "TIME" in feature:
                q1 = non_missing_data[feature].quantile(0.25)
                q3 = non_missing_data[feature].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 3 * iqr
                upper_bound = q3 + 3 * iqr
                outliers = non_missing_data[
                    (non_missing_data[feature] < lower_bound) | (non_missing_data[feature] > upper_bound)
                ]
                if len(outliers) > 0:
                    logger.info(
                        f"Feature {feature}: found {len(outliers)} outliers "
                        f"(range: {lower_bound:.2f} - {upper_bound:.2f})"
                    )
                sacc_file = sacc_file[
                    ~(
                        (sacc_file.index.isin(non_missing_data.index))
                        & ((sacc_file[feature] < lower_bound) | (sacc_file[feature] > upper_bound))
                    )
                ]
            elif "COUNT" in feature:
                upper_limit = non_missing_data[feature].quantile(0.99)
                outliers = non_missing_data[non_missing_data[feature] > upper_limit]
                if len(outliers) > 0:
                    logger.info(f"Feature {feature}: found {len(outliers)} outliers (upper limit: {upper_limit:.2f})")
                sacc_file = sacc_file[
                    ~((sacc_file.index.isin(non_missing_data.index)) & (sacc_file[feature] > upper_limit))
                ]

        removed_outliers = before_outlier_removal - len(sacc_file)
        if removed_outliers > 0:
            logger.info(f"Outlier removal: removed {removed_outliers} rows, remaining {len(sacc_file)} rows")
        return sacc_file

    def _fit_outlier_bounds(self, reference_data: pd.DataFrame, variables_to_fill: Dict[str, int]) -> Dict[str, Tuple[str, float, float]]:
        """Estimate outlier thresholds from the current training folds only."""
        bounds = {}
        for feature, fill_value in variables_to_fill.items():
            if feature not in reference_data.columns:
                continue

            indicator_col = f"{feature}_missing"
            if indicator_col in reference_data.columns:
                non_missing_data = reference_data[reference_data[indicator_col] == 0]
            else:
                non_missing_data = reference_data[reference_data[feature] != fill_value]
            if len(non_missing_data) == 0:
                logger.info(f"Feature {feature}: all training-fold values are missing; skipping outlier threshold fit")
                continue

            if "DURATION" in feature or "TIME" in feature:
                q1 = non_missing_data[feature].quantile(0.25)
                q3 = non_missing_data[feature].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 3 * iqr
                upper_bound = q3 + 3 * iqr
                bounds[feature] = ("range", float(lower_bound), float(upper_bound))
            elif "COUNT" in feature:
                upper_limit = non_missing_data[feature].quantile(0.99)
                bounds[feature] = ("upper", float("-inf"), float(upper_limit))
        return bounds

    def _apply_outlier_bounds(
        self,
        sacc_file: pd.DataFrame,
        bounds: Dict[str, Tuple[str, float, float]],
        context: str,
    ) -> pd.DataFrame:
        before_outlier_removal = len(sacc_file)
        for feature, (bound_type, lower_bound, upper_bound) in bounds.items():
            if feature not in sacc_file.columns:
                continue

            indicator_col = f"{feature}_missing"
            if indicator_col in sacc_file.columns:
                candidate_mask = sacc_file[indicator_col] == 0
            else:
                candidate_mask = pd.Series(True, index=sacc_file.index)

            if bound_type == "range":
                outlier_mask = candidate_mask & (
                    (sacc_file[feature] < lower_bound) | (sacc_file[feature] > upper_bound)
                )
            else:
                outlier_mask = candidate_mask & (sacc_file[feature] > upper_bound)

            if outlier_mask.any():
                logger.info(
                    f"{context}: removing {int(outlier_mask.sum())} rows for {feature} "
                    f"using training-fold outlier bounds"
                )
                sacc_file = sacc_file[~outlier_mask]

        removed_outliers = before_outlier_removal - len(sacc_file)
        if removed_outliers > 0:
            logger.info(
                f"{context}: fold-specific outlier removal removed {removed_outliers} rows, "
                f"remaining {len(sacc_file)} rows"
            )
        return sacc_file

    def _subjects_for_folds(self, folds: Collection[int]) -> List[int]:
        subjects = []
        for fold in folds:
            subjects.extend(self._folds[fold])
        return subjects

    def set_outlier_reference_folds(self, folds: Collection[int]):
        reference_folds = tuple(sorted(int(fold) for fold in folds))
        self._active_outlier_reference_folds = reference_folds
        if reference_folds in self._outlier_bounds_cache:
            return

        variables_to_fill = self._get_fill_values()
        reference_subjects = self._subjects_for_folds(reference_folds)
        reference_data = self._data[self._data["subj"].isin(reference_subjects)]
        bounds = self._fit_outlier_bounds(reference_data, variables_to_fill)
        self._outlier_bounds_cache[reference_folds] = bounds
        logger.info(
            f"Fitted fold-specific outlier bounds from training folds {list(reference_folds)} "
            f"for {len(bounds)} features"
        )

    def _data_for_folds(self, folds: Collection[int]) -> pd.DataFrame:
        folds = tuple(sorted(int(fold) for fold in folds))
        if self._active_outlier_reference_folds is None:
            logger.warning(
                "No active training-fold outlier reference is set; fitting thresholds from requested folds. "
                "Call train_word_vector_model(train_folds) before creating dev/test datasets."
            )
            self.set_outlier_reference_folds(folds)

        subjects = self._subjects_for_folds(folds)
        fold_data = self._data[self._data["subj"].isin(subjects)].copy()
        bounds = self._outlier_bounds_cache.get(self._active_outlier_reference_folds, {})
        context = f"folds={list(folds)}, reference_folds={list(self._active_outlier_reference_folds)}"
        return self._apply_outlier_bounds(fold_data, bounds, context)

    def _deduplicate_and_export(self, sacc_file: pd.DataFrame, run: int) -> pd.DataFrame:
        original_count = len(sacc_file)
        if config.feature_level == "word":
            sacc_file = sacc_file.drop_duplicates(subset=["subj", "text_id", "sn", "wn"], keep="last")
        else:
            sacc_file = sacc_file.drop_duplicates(subset=["subj", "text_id", "sn"], keep="first")

        logger.info(f"Rows before deduplication: {original_count}")
        logger.info(f"Rows after deduplication: {len(sacc_file)}")

        try:
            import os
            export_dir = "./data/cleaned"
            os.makedirs(export_dir, exist_ok=True)
            export_path = os.path.join(export_dir, f"eyetracking_cleaned_run_{run}.csv")
            sacc_file.to_csv(export_path, index=False)
            logger.info(f"Saved cleaned eyetracking data to {export_path} (rows={len(sacc_file)})")
        except Exception as e:
            logger.warning(f"Failed to save cleaned data: {e}")

        return sacc_file

    def _export_cleaning_debug(self, before_df: pd.DataFrame, after_df: pd.DataFrame, run: int) -> None:
        """Export per-subject and per-text cleaning summaries for debugging sample loss."""
        try:
            debug_dir = os.path.join(".", "data", "cleaned", f"debug_run_{run}")
            os.makedirs(debug_dir, exist_ok=True)

            def _subject_summary(df: pd.DataFrame, stage_name: str) -> pd.DataFrame:
                rows = (
                    df.groupby("subj", dropna=False)
                    .agg(
                        row_count=("subj", "size"),
                        unique_texts=("text_id", "nunique"),
                        unique_sentences=("sn", "nunique"),
                    )
                    .reset_index()
                )
                rows["stage"] = stage_name
                if "wn" in df.columns:
                    token_counts = (
                        df.groupby(["subj", "text_id", "sn"], dropna=False)["wn"]
                        .nunique()
                        .groupby("subj")
                        .sum()
                        .reset_index(name="unique_word_positions")
                    )
                    rows = rows.merge(token_counts, on="subj", how="left")
                return rows

            def _subject_text_summary(df: pd.DataFrame, stage_name: str) -> pd.DataFrame:
                rows = (
                    df.groupby(["subj", "text_id"], dropna=False)
                    .agg(
                        row_count=("subj", "size"),
                        unique_sentences=("sn", "nunique"),
                    )
                    .reset_index()
                )
                rows["stage"] = stage_name
                if "wn" in df.columns:
                    token_counts = (
                        df.groupby(["subj", "text_id", "sn"], dropna=False)["wn"]
                        .nunique()
                        .groupby(["subj", "text_id"])
                        .sum()
                        .reset_index(name="unique_word_positions")
                    )
                    rows = rows.merge(token_counts, on=["subj", "text_id"], how="left")
                return rows

            before_subject = _subject_summary(before_df, "before_cleaning")
            after_subject = _subject_summary(after_df, "after_cleaning")
            before_subject.to_csv(os.path.join(debug_dir, "subject_summary_before_cleaning.csv"), index=False)
            after_subject.to_csv(os.path.join(debug_dir, "subject_summary_after_cleaning.csv"), index=False)

            subject_compare = before_subject.merge(
                after_subject,
                on="subj",
                how="outer",
                suffixes=("_before", "_after"),
            ).fillna(0)
            subject_compare["dropped_rows"] = subject_compare["row_count_before"] - subject_compare["row_count_after"]
            subject_compare["dropped_sentences"] = subject_compare["unique_sentences_before"] - subject_compare["unique_sentences_after"]
            subject_compare["dropped_texts"] = subject_compare["unique_texts_before"] - subject_compare["unique_texts_after"]
            if "unique_word_positions_before" in subject_compare.columns and "unique_word_positions_after" in subject_compare.columns:
                subject_compare["dropped_word_positions"] = (
                    subject_compare["unique_word_positions_before"] - subject_compare["unique_word_positions_after"]
                )
            subject_compare.to_csv(os.path.join(debug_dir, "subject_cleaning_comparison.csv"), index=False)

            before_subject_text = _subject_text_summary(before_df, "before_cleaning")
            after_subject_text = _subject_text_summary(after_df, "after_cleaning")
            before_subject_text.to_csv(os.path.join(debug_dir, "subject_text_summary_before_cleaning.csv"), index=False)
            after_subject_text.to_csv(os.path.join(debug_dir, "subject_text_summary_after_cleaning.csv"), index=False)

            subject_text_compare = before_subject_text.merge(
                after_subject_text,
                on=["subj", "text_id"],
                how="outer",
                suffixes=("_before", "_after"),
            ).fillna(0)
            subject_text_compare["dropped_rows"] = (
                subject_text_compare["row_count_before"] - subject_text_compare["row_count_after"]
            )
            subject_text_compare["dropped_sentences"] = (
                subject_text_compare["unique_sentences_before"] - subject_text_compare["unique_sentences_after"]
            )
            if (
                "unique_word_positions_before" in subject_text_compare.columns
                and "unique_word_positions_after" in subject_text_compare.columns
            ):
                subject_text_compare["dropped_word_positions"] = (
                    subject_text_compare["unique_word_positions_before"]
                    - subject_text_compare["unique_word_positions_after"]
                )
            subject_text_compare.to_csv(
                os.path.join(debug_dir, "subject_text_cleaning_comparison.csv"),
                index=False,
            )
            logger.info(f"Saved cleaning debug summaries to {debug_dir}")
        except Exception as e:
            logger.warning(f"Failed to export cleaning debug summaries: {e}")

    def _clean_data(self, sacc_file, run):
        logger.info(f"clean before: {sacc_file.shape}")
        before_cleaning_df = sacc_file.copy()
        if config.L1 and config.demo:
            compreh = pd.read_excel("./data/L1/eyetracking.xlsx", sheet_name="Sheet2")
            compreh = compreh.rename(columns={"ID": "subj"})
            sacc_file = sacc_file.merge(
                compreh[["subj", "gender", "Age", "PPVT Normed", "Raven鈥檚 Raw Scores", "Astronomy", "Engineer", "Environment", "Math", "Physics", "Technology"]],
                on="subj",
                how="left"
            )
            logger.info(f"merge compreh: {sacc_file.shape}")
            sacc_file = sacc_file.dropna(subset=["text_id", "PPVT Normed", "Raven鈥檚 Raw Scores", "Astronomy"])
        # process L2 data
        if config.L2 and config.LHQ:
            sacc_file = self._process_l2_data(sacc_file)
             
        if not (config.LHQ and config.demo):
            # keep rows with valid text_id
            sacc_file = sacc_file.dropna(subset=["text_id"])
        logger.info(f"clean after dropna: {sacc_file.shape}")
        if self._test:
            sacc_file = sacc_file[sacc_file["subj"] <= config.num_test_subjects]
        else:
            pass
        variables_to_fill = self._get_fill_values()
        # fill missing values
        sacc_file = self._fill_missing_values(sacc_file, variables_to_fill)
        logger.info(f"subj num: {sacc_file['subj'].nunique()}")
        logger.info("Skipping global outlier removal; thresholds will be fitted from training folds during CV.")
             
        if config.mission == "classification":
            sacc_file = self._normalize_classification_labels(sacc_file)
        else:
            numeric_features = [f for f in variables_to_fill.keys() if f in sacc_file.columns]
            for feature in numeric_features:
                mean = sacc_file[feature].mean()
                std = sacc_file[feature].std()
                if std == 0:
                    std = 1
                sacc_file[feature] = (sacc_file[feature] - mean) / std

        sacc_file = self._deduplicate_and_export(sacc_file, run)
        self._export_cleaning_debug(before_cleaning_df, sacc_file, run)
        logger.info(f"clean after: {sacc_file.shape}")
        # logger.info(sacc_file["text_id"].value_counts())
        # inspect label distribution after cleaning
        try:
            label_col = config.label
            if label_col in sacc_file.columns:
                label_counts = sacc_file[label_col].value_counts(dropna=False)
                logger.info(f"Label distribution after cleaning:\n{label_counts.to_string()}")
                subj_label_summary = sacc_file.groupby('subj')[label_col].agg(['nunique', 'count'])
                subj_label_summary = subj_label_summary.rename(columns={'nunique': 'num_unique_labels', 'count': 'num_samples'})
                logger.info(f"Per-subject label summary (first 20 shown):\n{subj_label_summary.head(20).to_string()}")
        except Exception as e:
            logger.warning(f"Failed to compute label distribution summary: {e}")

        # generate statistics report
        self._generate_statistics_report(sacc_file)
        
        return sacc_file
    # Iterate over single trials.
    def _iter_trials(self, folds: Collection[int], data: pd.DataFrame = None) -> Iterator[pd.DataFrame]:
        data = self._data if data is None else data
        # Iterate over all folds
        for fold in folds:
            logger.debug(f"Processing fold: {fold}")
            # Iterate over all subjects in the fold
            for subj in self._folds[fold]:
                logger.debug(f"Processing subject: {subj}")
                subj_data = data[data["subj"] == subj]
                
                for text in subj_data["text_id"].unique():
                    text_data = subj_data[subj_data["text_id"] == text]
                    for sn in text_data["sn"].unique():  
                        trial_data = text_data[text_data["sn"] == sn] 
                        # logger.info(f"Trial data for text_id {text}, sentence {sn}: {trial_data}")
                        yield trial_data
    def stratified_fold_assignment(self, group_subjects, num_folds):
        logger.info(f"Starting stratified fold assignment with {num_folds} folds")
        logger.info(f"Group subjects: {[(group, len(subjects)) for group, subjects in group_subjects.items()]}")
        
        group_subjects = {group: subjects for group, subjects in group_subjects.items() if len(subjects) > 0}
        
        if not group_subjects:
            logger.error("No subjects found in any group!")
            raise ValueError("No subjects found in any group after filtering")
        
        if config.mission == "prediction":
            kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)
            all_subjects = []
            for group, subjects in group_subjects.items():
                all_subjects.extend(subjects)
            
            if len(all_subjects) == 0:
                logger.error("No subjects found for prediction task")
                raise ValueError("No subjects found for prediction task")
            
            folds = [[] for _ in range(num_folds)]
            for fold_idx, (_, test_idx) in enumerate(kf.split(all_subjects)):
                for idx in test_idx:
                    folds[fold_idx].append(all_subjects[idx])
        else:
            all_subjects = []
            all_groups = []
            for group, subjects in group_subjects.items():
                all_subjects.extend(subjects)
                all_groups.extend([group] * len(subjects))
            
            if len(all_subjects) == 0:
                logger.error("No subjects found for classification task")
                raise ValueError("No subjects found for classification task")
            
            logger.info(f"Total subjects: {len(all_subjects)}, Total groups: {len(set(all_groups))}")
            
            if len(set(all_groups)) < 2:
                logger.warning("Less than 2 groups found, using KFold instead of StratifiedKFold")
                kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)
                folds = [[] for _ in range(num_folds)]
                for fold_idx, (_, test_idx) in enumerate(kf.split(all_subjects)):
                    for idx in test_idx:
                        folds[fold_idx].append(all_subjects[idx])
            else:
                try:
                    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
                    folds = [[] for _ in range(num_folds)]
                    
                    for fold_idx, (_, test_idx) in enumerate(skf.split(all_subjects, all_groups)):
                        for idx in test_idx:
                            folds[fold_idx].append(all_subjects[idx])
                except ValueError as e:
                    logger.warning(f"StratifiedKFold failed: {e}, falling back to KFold")
                    kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)
                    folds = [[] for _ in range(num_folds)]
                    for fold_idx, (_, test_idx) in enumerate(kf.split(all_subjects)):
                        for idx in test_idx:
                            folds[fold_idx].append(all_subjects[idx])
        
        non_empty_folds = [fold for fold in folds if len(fold) > 0]
        if len(non_empty_folds) == 0:
            logger.error("All folds are empty!")
            raise ValueError("All folds are empty after assignment")
        
        logger.info(f"Successfully created {len(non_empty_folds)} non-empty folds")
        for i, fold in enumerate(folds):
            logger.info(f"Fold {i}: {len(fold)} subjects")
        
        return folds
    
    def _generate_statistics_report(self, data: pd.DataFrame):
        """Generate statistics reports and summary artifacts."""
        import os
        from scipy import stats

        stats_dir = f"./data/statistics/total{len(data):,}_subjnum{data['subj'].nunique():,}"
        os.makedirs(stats_dir, exist_ok=True)
        report_file = os.path.join(stats_dir, f"data_statistics_report_run_{self._run}.txt")
        processed_data = data.copy()
        significant_features = []

        with open(report_file, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("Data Preprocessing Statistics Report\n")
            f.write("=" * 80 + "\n\n")

            numeric_features = [col for col in processed_data.columns if pd.api.types.is_numeric_dtype(processed_data[col])]

            f.write("1. Basic Dataset Summary\n")
            f.write("-" * 40 + "\n")
            f.write(f"Total rows: {len(processed_data):,}\n")
            f.write(f"Unique subjects: {processed_data['subj'].nunique():,}\n")
            f.write(f"Unique text_id: {processed_data['text_id'].nunique():,}\n")
            f.write(f"Unique sn: {processed_data['sn'].nunique():,}\n")
            if config.feature_level == "word" and "wn" in processed_data.columns:
                f.write(f"Unique wn: {processed_data['wn'].nunique():,}\n")
            f.write(f"Feature level: {config.feature_level}\n")
            f.write(f"Configured feature count: {len(self._features):,}\n")
            f.write(f"Mission: {config.mission}\n")
            f.write(f"Label column: {config.label}\n\n")

            f.write("2. Label Distribution\n")
            f.write("-" * 40 + "\n")
            label_counts = processed_data[config.label].value_counts(dropna=False).sort_index()
            for label, count in label_counts.items():
                pct = (count / len(processed_data)) * 100 if len(processed_data) else 0
                f.write(f"Label {label}: {count:,} rows ({pct:.2f}%)\n")
            f.write("\n")

            f.write("3. Subject Distribution by Label\n")
            f.write("-" * 40 + "\n")
            subj_counts = processed_data.groupby(config.label)["subj"].nunique()
            for label, count in subj_counts.items():
                f.write(f"Label {label}: {count:,} unique subjects\n")
            f.write("\n")

            f.write("4. Numeric Feature Summary\n")
            f.write("-" * 40 + "\n")
            skip_cols = {"subj", "text_id", "sn", "wn"}
            for feature in numeric_features:
                if feature in skip_cols:
                    continue
                s = processed_data[feature]
                f.write(f"\nFeature: {feature}\n")
                f.write(f"  n={s.count():,}, missing={s.isna().sum():,}\n")
                f.write(
                    f"  mean={s.mean():.4f}, std={s.std():.4f}, min={s.min():.4f}, "
                    f"q25={s.quantile(0.25):.4f}, median={s.median():.4f}, q75={s.quantile(0.75):.4f}, max={s.max():.4f}\n"
                )

            if config.mission == "classification" and len(processed_data[config.label].dropna().unique()) == 2:
                f.write("\n5. Between-Group Welch t-tests\n")
                f.write("-" * 40 + "\n")
                groups = sorted(processed_data[config.label].dropna().unique())
                g0 = processed_data[processed_data[config.label] == groups[0]]
                g1 = processed_data[processed_data[config.label] == groups[1]]
                for feature in numeric_features:
                    if feature in skip_cols:
                        continue
                    x0 = g0[feature].dropna()
                    x1 = g1[feature].dropna()
                    if len(x0) > 1 and len(x1) > 1:
                        stat, p_value = stats.ttest_ind(x0, x1, equal_var=False)
                        sig = "***" if p_value < 0.001 else ("**" if p_value < 0.01 else ("*" if p_value < 0.05 else ""))
                        f.write(f"{feature}: t={stat:.4f}, p={p_value:.6f} {sig}\n")
                        if sig:
                            significant_features.append({"feature": feature, "p_value": p_value, "sig": sig})
                    else:
                        f.write(f"{feature}: insufficient data for t-test\n")

            if config.mission == "prediction":
                f.write("\n6. Feature-Label Correlation (Pearson r)\n")
                f.write("-" * 40 + "\n")
                for feature in numeric_features:
                    if feature in {"subj", "text_id", "sn", "wn", config.label}:
                        continue
                    corr = processed_data[feature].corr(processed_data[config.label])
                    f.write(f"{feature}: r={corr:.4f}\n")

            f.write("\n7. Data Quality Checks\n")
            f.write("-" * 40 + "\n")
            total_cells = len(processed_data) * len(processed_data.columns)
            missing_ratio = (processed_data.isna().sum().sum() / total_cells * 100) if total_cells else 0
            f.write(f"Overall missing ratio: {missing_ratio:.2f}%\n")
            f.write(f"Duplicated rows: {processed_data.duplicated().sum():,}\n")
            f.write("Rows by text_id:\n")
            for text_id, count in processed_data["text_id"].value_counts().sort_index().items():
                f.write(f"  text_id {text_id}: {count:,}\n")

            f.write("\n8. Quick Assessment\n")
            f.write("-" * 40 + "\n")
            if config.mission == "classification" and len(processed_data[config.label].dropna().unique()) == 2:
                if significant_features:
                    f.write(
                        f"Found {len(significant_features)} features with significant between-group differences.\n"
                    )
                else:
                    f.write("No significant between-group feature differences found.\n")
            else:
                f.write("Assessment section is focused on binary classification settings.\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("End of report\n")
            f.write("=" * 80 + "\n")

        # self._generate_eyetracking_correlation_analysis(processed_data, stats_dir, processed_data.columns)
        self._generate_group_mean_summary_table(processed_data, stats_dir, processed_data.columns)

        logger.info(f"Statistics report saved to: {report_file}")
        if config.dataanalysis_plot:
            # self._generate_ppt_tables(data, stats_dir, processed_data.columns)
            self._generate_visualizations(processed_data, stats_dir, processed_data.columns)
            # self._generate_eyetracking_correlation_analysis(processed_data, stats_dir, processed_data.columns)
        
    def _generate_ppt_tables(self, data: pd.DataFrame, stats_dir: str, numeric_features: list):
        import os
        from scipy import stats

        basic_stats = {
            "Statistic": ["Total Samples", "Subjects", "Texts", "Sentences", "Feature Count", "Task Type"],
            "Value": [
                f"{len(data):,}",
                f"{data['subj'].nunique():,}",
                f"{data['text_id'].nunique():,}",
                f"{data['sn'].nunique():,}",
                f"{len(self._features):,}",
                config.mission,
            ],
        }
        pd.DataFrame(basic_stats).to_csv(
            os.path.join(stats_dir, f"basic_statistics_ppt_run_{self._run}.csv"),
            index=False,
            encoding="utf-8-sig",
        )

        label_counts = data[config.label].value_counts().sort_index()
        label_stats = {"Label": [], "Count": [], "Percentage": []}
        for label, count in label_counts.items():
            label_stats["Label"].append(label)
            label_stats["Count"].append("{:,}".format(count))
            label_stats["Percentage"].append("{:.1f}%".format((count / len(data)) * 100))
        pd.DataFrame(label_stats).to_csv(
            os.path.join(stats_dir, f"label_distribution_ppt_run_{self._run}.csv"),
            index=False,
            encoding="utf-8-sig",
        )

        feature_summary = []
        for feature in numeric_features:
            if feature == config.label or feature not in data.columns:
                continue
            if not pd.api.types.is_numeric_dtype(data[feature]):
                continue
            series = pd.to_numeric(data[feature], errors="coerce")
            feature_summary.append(
                {
                    "Feature": feature,
                    "Sample Count": "{:,}".format(series.count()),
                    "Mean": round(series.mean(), 4),
                    "Std": round(series.std(), 4),
                    "Min": round(series.min(), 4),
                    "Max": round(series.max(), 4),
                }
            )
        pd.DataFrame(feature_summary).to_csv(
            os.path.join(stats_dir, f"feature_summary_ppt_run_{self._run}.csv"),
            index=False,
            encoding="utf-8-sig",
        )

        if config.mission == "classification" and len(data[config.label].unique()) == 2:
            groups = sorted(data[config.label].unique())
            group_diff_data = []
            for feature in numeric_features:
                if feature == config.label or feature not in data.columns:
                    continue
                if not pd.api.types.is_numeric_dtype(data[feature]):
                    continue
                group0_data = pd.to_numeric(
                    data[data[config.label] == groups[0]][feature], errors="coerce"
                ).dropna()
                group1_data = pd.to_numeric(
                    data[data[config.label] == groups[1]][feature], errors="coerce"
                ).dropna()
                if len(group0_data) > 1 and len(group1_data) > 1:
                    _, p_value = stats.ttest_ind(group0_data, group1_data, equal_var=False)
                    group_diff_data.append(
                        {
                            "Feature": feature,
                            "Group_0_Mean": round(group0_data.mean(), 4),
                            "Group_1_Mean": round(group1_data.mean(), 4),
                            "P_Value": round(p_value, 4),
                            "Significant": "Yes" if p_value < 0.05 else "No",
                        }
                    )
            pd.DataFrame(group_diff_data).to_csv(
                os.path.join(stats_dir, f"group_differences_ppt_run_{self._run}.csv"),
                index=False,
                encoding="utf-8-sig",
            )

        logger.info(f"PPT tables saved to: {stats_dir}")
    def _generate_visualizations(self, data: pd.DataFrame, stats_dir: str, numeric_features: list):
        """Generate visualization plots for the processed dataset."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            import os
            
            # Set font and chart style (English compatible)
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
            plt.rcParams['axes.unicode_minus'] = False
            sns.set_style("whitegrid")
            numeric_features = data.columns
            # 1. Label distribution pie chart
            plt.figure(figsize=(8, 6))
            label_counts = data[config.label].value_counts()
            plt.pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%', startangle=90)
            plt.title('Label Distribution')
            plt.savefig(os.path.join(stats_dir, f'label_distribution_run_{self._run}.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. Feature histograms (first 6 features)
            features_to_plot = numeric_features[:6]  # show first 6 features
            n_features = len(features_to_plot)
            
            if n_features > 0:
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                axes = axes.flatten()
                
                for i, feature in enumerate(features_to_plot):
                    if i < len(axes):
                        if config.mission == "classification":
                            # Plot grouped by label.
                            for label in sorted(data[config.label].unique()):
                                label_data = data[data[config.label] == label][feature]
                                axes[i].hist(label_data, alpha=0.7, label=f'GSRT group{label}', bins=20)
                            axes[i].set_title(f'{feature} Distribution')
                            axes[i].legend()
                        else:
                            # For regression, show overall distribution.
                            axes[i].hist(data[feature], bins=20, alpha=0.7)
                            axes[i].set_title(f'{feature} Distribution')    
                        axes[i].set_xlabel(feature)
                        axes[i].set_ylabel('Frequency')
                
                # Hide unused subplots.
                for i in range(n_features, len(axes)):
                    fig.delaxes(axes[i])
                
                plt.tight_layout()
                plt.savefig(os.path.join(stats_dir, f'feature_distributions_run_{self._run}.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()
            
            # 3. Correlation heatmap (for regression tasks)
            if config.mission == "prediction" and len(numeric_features) > 1:
                plt.figure(figsize=(10, 8))
                correlation_matrix = data[numeric_features + [config.label]].corr()
                # Remove any rows/columns with all NaN values
                correlation_matrix = correlation_matrix.dropna(how='all', axis=0).dropna(how='all', axis=1)
                sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0,  # annot=False to not show numbers
                           linewidths=0.5)
                plt.title('Feature Correlation Heatmap')
                plt.savefig(os.path.join(stats_dir, f'correlation_heatmap_run_{self._run}.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()
            
            # 4. Group comparison boxplots (classification)
            if config.mission == "classification" and len(data[config.label].unique()) > 1:
                features_to_plot = numeric_features[:4]  # show first 4 features
                
                if len(features_to_plot) > 0:
                    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
                    axes = axes.flatten()
                    
                    for i, feature in enumerate(features_to_plot):
                        if i < len(axes):
                            sns.boxplot(x=config.label, y=feature, data=data, ax=axes[i])
                            axes[i].set_title(f'{feature} Group Comparison')
                            axes[i].set_xlabel('Group')
                            axes[i].set_ylabel('Frequency')
                    
                    # Hide unused subplots.
                    for i in range(len(features_to_plot), len(axes)):
                        fig.delaxes(axes[i])
                    
                    plt.tight_layout()
                    plt.savefig(os.path.join(stats_dir, f'group_comparison_run_{self._run}.png'), 
                               dpi=300, bbox_inches='tight')
                    plt.close()
            
            logger.info(f"Visualization charts saved to: {stats_dir}")
            
        except ImportError:
            logger.warning("matplotlib or seaborn not installed; skipping visualization generation")
        except Exception as e:
            logger.warning(f"Failed to generate visualization charts: {e}")
    
    def _generate_group_mean_summary_table(self, data: pd.DataFrame, stats_dir: str, numeric_features: list):
        """Generate per-group mean summary and t-test table for binary classification."""
        import os
        import pandas as pd
        from scipy import stats

        if not (config.mission == "classification" and len(data[config.label].unique()) == 2):
            return

        groups = sorted(data[config.label].unique())
        records = []
        ttest_records = []
        excluded_cols = {config.label, "subj", "text_id", "sn", "wn"}
        for feature in numeric_features:
            if feature in excluded_cols or feature not in data.columns:
                continue
            if not pd.api.types.is_numeric_dtype(data[feature]):
                continue
            feature_data = data
            indicator_col = f"{feature}_missing"
            if indicator_col in data.columns:
                feature_data = data[data[indicator_col] == 0]
            g0 = pd.to_numeric(
                feature_data[feature_data[config.label] == groups[0]][feature], errors="coerce"
            ).dropna()
            g1 = pd.to_numeric(
                feature_data[feature_data[config.label] == groups[1]][feature], errors="coerce"
            ).dropna()
            records.append({
                "Feature": feature,
                "Group_0_Mean": round(g0.mean(), 4) if len(g0) else np.nan,
                "Group_1_Mean": round(g1.mean(), 4) if len(g1) else np.nan,
                "Group_0_N": int(len(g0)),
                "Group_1_N": int(len(g1)),
            })
            if len(g0) > 1 and len(g1) > 1:
                t_stat, p_value = stats.ttest_ind(g0, g1, equal_var=False)
                ttest_records.append({
                    "Feature": feature,
                    "t_stat": round(float(t_stat), 6),
                    "p_value": round(float(p_value), 6),
                })

        pd.DataFrame(records).to_csv(
            os.path.join(stats_dir, "group_mean_summary_table.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        if ttest_records:
            pd.DataFrame(ttest_records).to_csv(
                os.path.join(stats_dir, "group_ttest_results.csv"),
                index=False,
                encoding="utf-8-sig",
            )
        logger.info("Generated group mean and t-test summary tables")
    def _generate_eyetracking_correlation_analysis(self, data: pd.DataFrame, stats_dir: str, numeric_features: list):
        """Generate eyetracking feature correlation analysis artifacts."""
        import os

        try:
            available_features = [f for f in config.features if f in data.columns]
            if len(available_features) < 2:
                logger.warning("No enough eyetracking features for correlation analysis")
                return

            corr = data[available_features].corr()
            corr.to_csv(
                os.path.join(stats_dir, f"eyetracking_correlation_matrix_run_{self._run}.csv"),
                encoding="utf-8-sig",
            )

            try:
                import matplotlib.pyplot as plt
                import seaborn as sns

                plt.figure(figsize=(10, 8))
                sns.heatmap(corr, cmap="coolwarm", center=0)
                plt.title("Eyetracking Feature Correlation")
                plt.tight_layout()
                plt.savefig(
                    os.path.join(stats_dir, f"eyetracking_correlation_heatmap_run_{self._run}.png"),
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close()
            except ImportError:
                logger.warning("matplotlib or seaborn not installed; skipping heatmap")

            logger.info("Generated eyetracking correlation analysis artifacts")
        except Exception as e:
            logger.error(f"Failed eyetracking correlation analysis: {e}")

    def iter_folds(
        self, folds: Collection[int], word_vector_model: WordVectorModel
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, int, int]]:
        """
        Iterate over trials and yield tuples: (X, y, subj, text_id).
        In smash mode, text_id is used for run-based filtering.
        """
        fold_data = self._data_for_folds(folds)
        for trial_data in self._iter_trials(folds, fold_data):
            text_ids = trial_data["text_id"].unique()
            for text_id in text_ids:
                text_data = trial_data[trial_data["text_id"] == text_id]
                sns = text_data["sn"].unique()
                
                for sn in sns:
                    sn_data = text_data[text_data["sn"] == sn]
                    
                    if config.feature_level == "word":
                        
                        word_vectors = word_vector_model.get_word_vectors(self._stimuli[text_id][sn])
                        feature_vectors = []
                        for wn in range(len(word_vectors)):
                            rows = sn_data[sn_data["wn"] == wn]
                            if len(rows) == 0:
                                eyetracking_vector = torch.zeros((self.num_features,))
                            else:
                                assert len(rows) == 1, f"More than 1 row for word {wn} (text_id={text_id}, sn={sn})"
                                _, row = next(rows.iterrows())
                                eyetracking_vector = torch.tensor(
                                    list(row[self._features]), dtype=torch.float
                                )
                            if word_vector_model == NoWordVectors:
                                feature_vectors.append(eyetracking_vector)
                            else:
                                word_vectors = word_vector_model.get_word_vectors(self._stimuli[text_id][sn])

                                feature_vectors.append(
                                    torch.concat(
                                        (
                                            eyetracking_vector,
                                            word_vectors[wn],
                                        )
                                    )
                                )
                        
                        label = sn_data[config.label].unique().item()
                        subj = sn_data["subj"].unique().item()
                        X = torch.stack(feature_vectors)
                        y = torch.tensor(label, dtype=torch.float)
                
                    else:
                        assert len(sn_data) == 1, f"More than 1 row for sentence-level feature (text_id={text_id}, sn={sn})"
                        _, row = next(sn_data.iterrows())
                        
                        eyetracking_vector = torch.tensor(
                            list(row[self._features]), dtype=torch.float
                        )
                        
                        word_vectors = word_vector_model.get_word_vectors(self._stimuli[text_id][sn])
                        
                        if word_vector_model == NoWordVectors:
                            feature_vector = eyetracking_vector
                        else:
                            if len(word_vectors) > 0:
                                flattened_word_vectors = torch.cat(word_vectors)
                                feature_vector = torch.cat((eyetracking_vector, flattened_word_vectors))
                            else:
                                feature_vector = eyetracking_vector
                        
                        label = sn_data[config.label].unique().item()
                        subj = sn_data["subj"].unique().item()
                        
                        X = feature_vector.unsqueeze(0)
                        y = torch.tensor(label, dtype=torch.float)
                    yield X, y, subj, text_id, sn - 1
    @property
    def num_features(self) -> int:
        """Number of features per word (excluding word vector dimensions)."""
        return len(self._features)

    @property
    def max_sentence_length(self):
        data_copy = self._data.copy()
        max_s_len = max(data_copy.groupby(by=["subj", "text_id", "sn"]).size())
        return max_s_len

    @property
    def max_number_of_sentences(self):
        data_copy = self._data.copy()
        max_s_count = data_copy.groupby(by="subj").sn.unique()
        return max([len(x) for x in max_s_count])
    def train_word_vector_model(self, folds: Collection[int]) -> WordVectorModel:
        self.set_outlier_reference_folds(folds)
        training_data = self._data_for_folds(folds)
        word_vector_model = self._word_vector_type(**self._word_vector_kwargs)
        word_vector_model.train(training_data, self._stimuli)
        return word_vector_model

    
class PretrainingDataPreprocessor(EyetrackingDataPreprocessor):
    def __init__(
        self,
        features: Collection[str],
        *,
        word_vector_type: Type[WordVectorModel] = NoWordVectors,
        word_vector_kwargs: dict = None,
        preprocessing: Dict[str, Callable] = None,
    ):
        super().__init__(
            features=features,
            word_vector_type=word_vector_type,
            word_vector_kwargs=word_vector_kwargs,
            preprocessing=preprocessing,
        )
        # sents per subjects
        stimuli_data = pd.read_excel("./data/stimuli_info.xlsx", index_col=None)
        stimuli_data.columns = stimuli_data.columns.str.lower()
        stimuli_data = stimuli_data.astype({"wn": int, "sn": int, "text_id": int, "item": str})
        self._stimuli = {}
        for text_id in stimuli_data["text_id"].unique():
            self._stimuli[text_id] = {}
            text_data = stimuli_data[stimuli_data["text_id"] == text_id]
            for sn in text_data["sn"].unique():
                sn_data = text_data[text_data["sn"] == sn].sort_values("wn")
                self._stimuli[text_id][sn] = list(sn_data["item"])

        self._word_vector_type = word_vector_type
        self._word_vector_kwargs = word_vector_kwargs or {}
        

    @property
    def num_features(self) -> int:
        """Number of features per word (excluding word vector dimensions)."""
        return len(self._features)

    def train_word_vector_model(self, folds: Collection[int]) -> WordVectorModel:
        word_vector_model = self._word_vector_type(**self._word_vector_kwargs)
        word_vector_model.train(self._data, self._stimuli)
        return word_vector_model

    def _iter_trials(self) -> Iterator[pd.DataFrame]:
        for subj in self._subjects:
            subj_data = self._data[self._data["subj"] == subj]
            # Iterate over all text_ids for this subject
            for text_id in subj_data["text_id"].unique():
                text_data = subj_data[subj_data["text_id"] == text_id]
                # Iterate over all sentences (sn) for this text_id
                for sn in text_data["sn"].unique():
                    trial_data = text_data[text_data["sn"] == sn]
                    if len(trial_data["text_id"].unique()) != 1:
                        logger.error(f"Multiple text_ids found in trial_data: {trial_data['text_id'].unique()}")
                        raise ValueError(f"Multiple text_ids found in trial_data: {trial_data['text_id'].unique()}")
                    yield trial_data

    def iter_data(
        self, word_vector_model: WordVectorModel
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, int]]:
        for trial_data in self._iter_trials():
            text_id = trial_data["text_id"].unique().item()  # current text id
            sn = trial_data["sn"].unique().item()  # current sentence id
            word_vectors = [torch.zeros((word_vector_model.dimensions(),)) for _ in self._stimuli[text_id][sn]]
            word_vectors = word_vector_model.get_word_vectors(self._stimuli[text_id][sn])  # current token vectors
            feature_vectors = []
            for wn in range(len(word_vectors)):  # iterate token index
                rows = trial_data[
                    (trial_data["text_id"] == text_id) &  # filter by text_id
                    (trial_data["sn"] == sn) &  # filter by sn
                    (trial_data["wn"] == wn)  # filter by wn
                ]
                if len(rows) == 0:
                    # Use zeros when eyetracking row is missing.
                    eyetracking_vector = torch.zeros((self.num_features,))
                else:
                    assert len(rows) == 1, f"More than 1 row for word {wn} (text_id={text_id}, sn={sn})"
                    _, row = next(rows.iterrows())
                    eyetracking_vector = torch.tensor(
                        list(row[self._features]), dtype=torch.float
                    )
                # Concatenate eyetracking features and word vectors.
                feature_vectors.append(
                    torch.concat(
                        (
                            eyetracking_vector,
                            word_vectors[wn],
                        )
                    )
                )
            # dummy label, will be masked later
            label = 0
            subj = trial_data["subj"].unique().item()
            X = torch.stack(feature_vectors)
            y = torch.tensor(label, dtype=torch.float)
            yield X, y, subj

    @property
    def max_number_of_sentences(self):
        data_copy = self._data.copy()
        max_s_count = data_copy.groupby(by="subj").sn.unique()
        return max([len(x) for x in max_s_count])


class EyetrackingDataset(Dataset):
    def __init__(
        self,
        preprocessor: EyetrackingDataPreprocessor,
        word_vector_model: WordVectorModel,
        folds: Collection[int],
        batch_subjects: bool = False,
        run: int = 0,
    ):
        self.run = run
        
        raw_sentences = list(preprocessor.iter_folds(folds, word_vector_model))
        if config.smash and run > 0:
            self.all_sentences = raw_sentences
            self.sentences, self.sentence_metadata = self._filter_sentences_by_run(raw_sentences, run)
        else:
            self.sentences = [(X, y, subj) for X, y, subj, _, _ in raw_sentences]
            self.sentence_metadata = [
                {"text_id": text_id, "sentence_id": sentence_id}
                for _, _, _, text_id, sentence_id in raw_sentences
            ]

        shuffle_word_order = (
            config.shuffle_seq_control
            or config.shuffle_word_order_control
        )
        if shuffle_word_order:
            self.sentences = self._apply_sequence_shuffle_control(self.sentences)
            
        self._subjects = list(np.unique([subj for _, _, subj in self.sentences]))
        self.num_features = preprocessor.num_features + word_vector_model.dimensions()
        self.batch_subjects = batch_subjects
        self.max_sentence_length = preprocessor.max_sentence_length
        self.max_number_of_sentences = preprocessor.max_number_of_sentences
    
        logger.debug(f"num_features: {self.num_features}")
        logger.debug(
            f"smash mode={config.smash}, run={run}, subjects={len(self._subjects)}, samples={len(self.sentences)}"
        )
        if shuffle_word_order:
            logger.info(
                "Word-order shuffle control is ON: token/time-step order is randomly "
                "permuted within each sentence."
            )
        if config.shuffle_subject_sentences_control:
            logger.info(
                "Within-subject sentence shuffle control is ON: sentence order is randomly permuted."
            )

    def _apply_sequence_shuffle_control(self, sentences):
        """Shuffle time order inside each sentence sequence for control experiments."""
        shuffled_sentences = []
        base_seed = int(config.seed) + int(self.run) * 100000
        for idx, (X, y, subj) in enumerate(sentences):
            if X.dim() >= 2 and X.size(0) > 1:
                g = torch.Generator()
                g.manual_seed(base_seed + idx)
                perm = torch.randperm(X.size(0), generator=g)
                X = X.index_select(0, perm)
            shuffled_sentences.append((X, y, subj))
        return shuffled_sentences

    def _shuffle_subject_sentences(self, subject_sentences, subject):
        """Return a reproducible permutation of one subject's sentences."""
        if len(subject_sentences) <= 1:
            return subject_sentences

        generator = torch.Generator()
        seed = int(config.seed) + int(self.run) * 100000 + int(subject) * 1000
        generator.manual_seed(seed)
        permutation = torch.randperm(len(subject_sentences), generator=generator).tolist()
        return [subject_sentences[index] for index in permutation]
    
    def _filter_sentences_by_run(self, sentences, run):
        """Filter sentence samples based on the run setting."""
        filtered_sentences = []
        filtered_metadata = []
        for sentence in sentences:
            X, y, subj, text_id, sentence_id = sentence
            if text_id == run:
                filtered_sentences.append((X, y, subj))
                filtered_metadata.append({
                    "text_id": text_id,
                    "sentence_id": sentence_id,
                })
        
        logger.info(
            f"smash mode filtering by run={run}: before={len(sentences)}, after={len(filtered_sentences)}"
        )
        return filtered_sentences, filtered_metadata

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        if self.batch_subjects:
            subject = self._subjects[index]
            subject_sentences = [
                (X, y, subj) for X, y, subj in self.sentences if subj == subject
            ]
            if config.shuffle_subject_sentences_control:
                subject_sentences = self._shuffle_subject_sentences(
                    subject_sentences, subject
                )
            X = torch.stack(
                [
                    F.pad(X, (0, 0, 0, self.max_sentence_length - X.size(0)))
                    for X, _, _ in subject_sentences
                ]
            )
            X = F.pad(X, (0, 0, 0, 0, 0, self.max_number_of_sentences - X.size(0)))
            y = torch.stack([y for _, y, _ in subject_sentences]).unique()
            return X, y, subject

        else:
            X, y, subj = self.sentences[index]
            X = F.pad(X, (0, 0, 0, self.max_sentence_length - X.size(0)))
            return X, y, subj

    def __len__(self) -> int:
        if self.batch_subjects:
            return len(self._subjects)
        else:
            return len(self.sentences)

    def standardize(self, mean: torch.Tensor, sd: torch.Tensor):
        self.sentences = [
            (apply_standardization(X, mean, sd), y, subj)
            for X, y, subj in self.sentences
        ]


class PretrainingDataset(EyetrackingDataset):
    def __init__(
        self,
        preprocessor: PretrainingDataPreprocessor,
        word_vector_model: WordVectorModel,
    ):
        self.sentences = list(preprocessor.iter_data(word_vector_model))
        self.num_et_features = preprocessor.num_features
        self.num_features = preprocessor.num_features + word_vector_model.dimensions()
        self.masked_sentences = self.mask_sentences()
        self._subjects = list(np.unique([subj for _, _, subj in self.sentences]))
        self.max_sentence_length = preprocessor.max_sentence_length
        self.max_number_of_sentences = preprocessor.max_number_of_sentences

    def mask_sentences(self):
        masked_sentences = []
        for i, sentence in enumerate(self.sentences):
            X, y, subj = sentence
            sentence_length = X.shape[0]
            # logger.info(f"Sentence {i}: subject={subj}, length={sentence_length}")
            if sentence_length < 2:
                logger.warning(f"Skipping sentence {i} (subject={subj}) with length {sentence_length}")
                continue
            t_mask = random.sample(range(0, X.shape[0]), 2)
            for t in t_mask:
                X_masked = X.clone()
                y_masked = X_masked[t, 0:self.num_et_features].clone()
                X_masked[t, 0:self.num_et_features] = 0
                masked_sentences.append((X_masked, y_masked, subj))
        return masked_sentences

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        X, y, subj = self.masked_sentences[index]
        X = F.pad(X, (0, 0, 0, self.max_sentence_length - X.size(0)))
        return X, y, subj

    def __len__(self) -> int:
        return len(self.sentences)


