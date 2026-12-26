# Customer segmentation

[Try the hosted demo](https://sivamdangua.pages.dev/scatter/)

I wanted to see how much the choice of k changes a customer segmentation. I used two features so I could plot every point and check whether the groups made sense to me.

I standardize income and spending score before fitting K-Means. Otherwise the units I choose for income can change which customers end up together. I try up to eight clusters and pick the highest silhouette score. I also plot inertia so I can see what I gain by adding another group.

## Try it

Use Python 3.11 or newer with a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python segment.py
```

On my 360 synthetic rows, the model picked four clusters with a silhouette score of 0.702. I generated the sample around four centers, so finding four groups here is a sanity check. The same choice may make no sense for a store's actual customers.

![Sample customer groups and model selection curves](example.svg)

## Check a different dataset

Run `python segment.py --csv customers.csv --out trial1`. Use a fresh output folder. The CSV needs the header `income,score`, with income in thousands and a score from 0 to 100. Use 10 to 10,000 rows, up to 2 MB. Leave out names, contact details and account numbers.

I start with profiles.csv to compare group sizes and means. labels.csv follows the input order, metrics.csv has one row per k and segments.svg shows the groups. Keep the outputs private when using real data.

For large inputs I estimate silhouette on up to 2,000 points. I refit on five 80 percent samples and compare assignments on the full dataset using the adjusted Rand index. The sample scored 1.000 across those runs. That measures consistency on these points. It tells me nothing about future purchases or whether a marketing campaign will work.

## Interactive version

Open index.html to try the seven fitted models. The plot uses the fixed synthetic sample. The CSV export includes assignments for the selected model. Running the Python script on a custom CSV produces separate local reports and leaves the public sample unchanged.
