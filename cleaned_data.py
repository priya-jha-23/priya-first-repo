import pandas as pd

class CustomerDataCleaner:
    def __init__(self, filepath):
        self.df = pd.read_csv(filepath)

    def handle_missing_values(self):
        # Drop rows where 'CustomerID' is missing
        self.df = self.df.dropna(subset=['CustomerID'])

        total_rows = len(self.df)
        missing_tenure_count = self.df['Tenure'].isnull().sum()
        missing_tenure_ratio = missing_tenure_count / total_rows

        if missing_tenure_ratio <= 0.02:
            self.df = self.df.dropna(subset=['Tenure'])
            print(f"Dropped {missing_tenure_count} rows with missing Tenure ({missing_tenure_ratio:.2%}).")
        else:
            median_tenure = self.df['Tenure'].median()
            self.df['Tenure'] = self.df['Tenure'].fillna(median_tenure)
            print(f"Imputed missing Tenure with median ({median_tenure}).")

        # Fill other numeric columns (excluding Tenure) with median
        numeric_cols = self.df.select_dtypes(include='number').columns
        for col in numeric_cols:
            if col != 'Tenure':
                median_val = self.df[col].median()
                self.df[col] = self.df[col].fillna(median_val)

        # Fill missing Gender with mode
        if 'Gender' in self.df.columns:
            mode_gender = self.df['Gender'].mode()[0]
            self.df['Gender'] = self.df['Gender'].fillna(mode_gender)

        print("\nMissing values after cleaning:")
        print(self.df.isnull().sum())

    def handle_outliers(self):
        numeric_cols = self.df.select_dtypes(include='number').columns
        for col in numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            # Replace outliers with median
            median_val = self.df[col].median()
            outliers = (self.df[col] < lower_bound) | (self.df[col] > upper_bound)
            self.df.loc[outliers, col] = median_val

        print("\nOutliers handled: values replaced with median.")

    def save_cleaned_data(self, output_path='cleaned_customer_data.csv'):
        self.df.to_csv(output_path, index=False)
        print(f"\nCleaned data saved to {output_path}")


def main():
    cleaner = CustomerDataCleaner('customer_data.csv')
    cleaner.handle_missing_values()
    cleaner.handle_outliers()
    cleaner.save_cleaned_data()


if __name__ == "__main__":
    main()
