# Train and Deploy Keras model with Nvidia Triton Engine

## training mnist digit classifier model

Run the mock python training code
```bash
pip install -r examples/keras/requirements.txt
python examples/keras/train_keras_mnist.py
```

The output will be a model created on the project "serving examples", by the name "train keras model"

## setting up the serving service

Prerequisites, Keras/Tensorflow models require Triton engine support, please use `docker-compose-triton.yml` / `docker-compose-triton-gpu.yml` or if running on Kubernetes, the matching helm chart.

1. Create serving Service: `modelpilot create --name "serving example"` (write down the service ID)
2. Create model endpoint:

 `modelpilot --id <service_id> model add --engine triton --endpoint "test_model_keras" --preprocess "examples/keras/preprocess.py" --name "train keras model - serving_model" --project "serving examples" --input-size 1 784 --input-name "dense_input" --input-type float32 --output-size -1 10 --output-name "activation_2" --output-type float32
`

Or auto update

`modelpilot --id <service_id> model auto-update --engine triton --endpoint "test_model_auto" --preprocess "examples/keras/preprocess.py" --name "train keras model - serving_model" --project "serving examples" --max-versions 2
  --input-size 1 784 --input-name "dense_input" --input-type float32
  --output-size -1 10 --output-name "activation_2" --output-type float32`

Or add Canary endpoint

`modelpilot --id <service_id> model canary --endpoint "test_model_auto" --weights 0.1 0.9 --input-endpoint-prefix test_model_auto`

3. Make sure you have the `modelpilot` `docker-compose-triton.yml` (or `docker-compose-triton-gpu.yml`) running, it might take it a minute or two to sync with the new endpoint.

4. Test the new endpoint using the image included in this repository. Run this from the repository root (the first call may take longer while the model is pulled):

```bash
curl -X POST "http://127.0.0.1:8080/serve/test_model_keras" \
  -H "Content-Type: image/jpeg" --data-binary "@examples/pytorch/5.jpg"
```

> **_Notice:_**  You can also change the serving service while it is already running!
This includes adding/removing endpoints, adding canary model routing etc.
by default new endpoints/models will be automatically updated after 1 minute