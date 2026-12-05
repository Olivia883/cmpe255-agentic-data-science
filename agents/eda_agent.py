# Analyzes training data and produces visualizations
# without accessing the reserved hold-out dataset.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .supervisor_agent import (
    BaseAgent,
    ARTIFACTS_DIR,
    NUMERIC_FEATURES,
    TARGET,
)

class EDAAgent(BaseAgent):
    # Performs exploratory data analysis

    def __init__(self, llm=None):
        super().__init__(
            name="EDA Agent",
            skill_name="exploratory-data-analysis",
            llm=llm,
        )

        self.figures_dir = ARTIFACTS_DIR / "figures"

        # Create figures folder
        self.figures_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Set plot style
        sns.set_theme(style="whitegrid")

    def save_figure(self, filename):
        # Save chart as image

        plt.tight_layout()
        plt.savefig(
            self.figures_dir / filename,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close()

    def plot_class_distribution(self, data):
        # Plot target distribution

        plt.figure(figsize=(7, 5))
        sns.countplot(
            data=data,
            x=TARGET,
        )

        plt.title(
            "Training Data: Survival Distribution"
        )

        plt.xlabel(
            "Survival (0 = No, 1 = Yes)"
        )

        plt.ylabel("Passenger Count")

        self.save_figure(
            "class_distribution.png"
        )

    def plot_missing_values(self, data):
        # Plot missing values

        plt.figure(figsize=(9, 5))
        data.isna().sum().sort_values(
            ascending=False
        ).plot(kind="bar")

        plt.title(
            "Missing Values in Training Data"
        )

        plt.ylabel("Missing Values")
        plt.xticks(rotation=45)

        self.save_figure(
            "missing_values.png"
        )

    def plot_numeric_distributions(self, data):
        # Plot numeric feature distributions

        for feature in NUMERIC_FEATURES:
            plt.figure(figsize=(7, 5))

            sns.histplot(
                data=data,
                x=feature,
                bins=25,
            )

            plt.title(
                f"Training Distribution: {feature}"
            )

            plt.ylabel("Frequency")

            self.save_figure(
                f"{feature}_distribution.png"
            )

    def plot_survival_by_class(self, data):
        # Plot survival by passenger class

        plt.figure(figsize=(7, 5))
        sns.barplot(
            data=data,
            x="pclass",
            y=TARGET,
            errorbar=None,
        )

        plt.title(
            "Survival Rate by Passenger Class"
        )

        plt.ylabel("Survival Rate")
        plt.ylim(0, 1)

        self.save_figure(
            "survival_by_class.png"
        )

    def plot_survival_by_sex(self, data):
        # Plot survival by sex

        plt.figure(figsize=(7, 5))
        sns.barplot(
            data=data,
            x="sex",
            y=TARGET,
            errorbar=None,
        )

        plt.title(
            "Survival Rate by Sex"
        )

        plt.ylabel("Survival Rate")
        plt.ylim(0, 1)

        self.save_figure(
            "survival_by_sex.png"
        )

    def plot_correlation_matrix(self, data):
        # Plot feature correlations

        numeric = data.select_dtypes(
            include="number"
        )

        plt.figure(figsize=(9, 7))
        sns.heatmap(
            numeric.corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
        )

        plt.title(
            "Training Data Correlation Matrix"
        )

        self.save_figure(
            "correlation_matrix.png"
        )

    def run(self, state):
        # Run EDA on training data only

        self.log(
            state,
            "Starting exploratory data analysis."
        )

        X_train = state["X_train"]
        y_train = state["y_train"]

        # Combine features and target
        data = X_train.copy()
        data[TARGET] = y_train

        # Create EDA summary
        summary = {
            "dataset_scope": "training_only",
            "rows": int(len(data)),
            "columns": int(len(data.columns)),

            "missing_values": {
                column: int(count)
                for column, count in (
                    data.isna().sum().items()
                )
            },

            "missing_percentages": {
                column: float(value)
                for column, value in (
                    data.isna().mean() * 100
                ).items()
            },

            "class_distribution": {
                str(label): int(count)
                for label, count in (
                    y_train.value_counts().items()
                )
            },

            "duplicate_feature_rows": int(
                X_train.duplicated().sum()
            ),
        }

        # Review EDA summary
        self.consult_skill(
            state,
            task="Review training-only exploratory analysis.",
            context=summary,
        )

        # Generate visualizations
        self.plot_class_distribution(data)
        self.plot_missing_values(data)
        self.plot_numeric_distributions(data)
        self.plot_survival_by_class(data)
        self.plot_survival_by_sex(data)
        self.plot_correlation_matrix(data)

        reports_dir = ARTIFACTS_DIR / "reports"

        # Create reports folder
        reports_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Save descriptive statistics
        data.describe(include="all").to_csv(
            reports_dir
            / "descriptive_statistics.csv"
        )

        # Save EDA summary
        self.write_json(
            reports_dir / "eda_summary.json",
            summary,
        )

        state["eda_summary"] = summary
        self.log(
            state,
            "Exploratory analysis completed."
        )

        return state