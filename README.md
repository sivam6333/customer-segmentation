# Customer segmentation with K-means

Compare candidate cluster counts on annual income and spending score. The included demonstration uses 360 synthetic customers generated with a fixed seed. On this example, k=4 had the highest silhouette score (0.702). This shows the pipeline on constructed data. It does not establish real marketing segments.

![Synthetic customer clusters, inertia and silhouette scores](example.svg)

## Reading the result

Each point represents one synthetic customer. K-means assigns each customer to the nearest center in standardized feature space. The chart converts the centers back to the original units. Because inertia generally falls as k grows, the comparison uses silhouette scores to choose between candidate values.

The sample generator creates four groups. Recovering four clusters is a sanity check, not evidence that four groups will fit another dataset.

## Reproduce

Use a fresh Python environment. Run the following from the repository root.

    python -m pip install -r requirements.txt
    python segment.py
    python -m unittest -v

Open output/segments.svg in a browser. The crosses mark the cluster centers in the original units. The output folder also contains metrics.csv and labels.csv, with one cluster ID per input row in the original order.

## Use another dataset

Run `python segment.py --csv customers.csv --out output`. Include a header and exactly two numeric columns in this order.

    income_thousands,spending_score
    54,77
    30,48

Use a file up to 2 MB with 10–10,000 complete rows, nonnegative income and scores from 0 through 100. Do not include customer identifiers.

StandardScaler gives the two features comparable weight. K-means uses 20 initializations and a fixed seed. The script evaluates k=2 through 8 where supported by the data. Silhouette scoring uses at most 2,000 rows. Larger datasets use a seeded subset with a fallback for underrepresented clusters. Keep input files and output folders private. The chart can reveal individual values. Compare the inertia curve with the silhouette result and validate the business meaning of any proposed segmentation. Cluster IDs have no natural ordering.
