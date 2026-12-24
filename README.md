# Wine Classification ML API

## Description

The goal of this project is to present a simple application using:

- **Kedro** to organize data science code
- **MLflow** for model logging and registry
- **FastAPI** to serve the trained model

The application was built using the Wine dataset. **XGBoost** was the chosen algorithm to tackle this multi-label classification problem, with **GridSearchCV** employed to fine-tune the model parameters.

## Installation

1. To execute the notebook or the pipeline, you need Python 3.11, Java (used by Spark) and the dependencies of the Kedro project:

    ```bash
    python3.11 -m venv .venv
    source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ```

2. To run the FastAPI container, you need to install **Docker**. Follow the [official Docker documentation](https://docs.docker.com/get-docker/) for installation instructions.

## Running the Notebook and Pipeline

The model was trained using the code available in the `train_wine_model.ipynb` notebook.

Alternatively, you can run the model as a Kedro pipeline by executing the following command:

```bash
kedro run --pipeline=train_wine_model
```

## Model Versioning

The model versioning can be seen at the MLflow UI.

```bash
mlflow ui
```

This will launch the MLflow interface, where you can explore the existing experiment and check the first version of the model, which is already loaded in the container.


## Running the API

To run the API, first build the Docker image and then run it. The API source code can be found in `/src/fastapi`.

1. Build the Docker image:

    ```bash
    docker build -t wine-api ./src/fastapi
    ```

2. Run the Docker container:

    ```bash
    docker run -d -p 8000:8000 wine-api
    ```

Once the container is up, the API will be available at [http://localhost:8000/](http://localhost:8000/).

## API Endpoints and Documentation

The available API endpoints, including their request and response formats, can be explored in the Swagger UI. Once the API is running, navigate to [http://localhost:8000/docs](http://localhost:8000/docs) to view the interactive documentation.

Example request:

```bash
curl -X POST http://localhost:8000/api/predict -H "Content-Type: application/json" -d '{
  "alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6,
  "magnesium": 127, "total_phenols": 2.8, "flavanoids": 3.06, "nonflavanoid_phenols": 0.28,
  "proanthocyanins": 2.29, "color_intensity": 5.64, "hue": 1.04,
  "od280_od315_of_diluted_wines": 3.92, "proline": 1065
}'
# {"prediction_label":"class_0","prediction_score":0.9956}
```

---

> **About this version:** the original project was written without AI. On December 24, 2026, the repository was revitalized with the help of AI (Claude). [See the original version](https://github.com/ciriatico/Wine-ML-API/tree/v1.0.0).
>
> What the AI did:
> - Reduced the API image from about 3 GB to 630 MB by using the CPU-only build of XGBoost.
> - Fixed the project test, and added installation steps and an example request.
