const BASE='http://localhost:8000';
export async function getModels(){const r=await fetch(`${BASE}/models`);if(!r.ok)throw new Error('Could not load available models.');return r.json();}
export async function predict(file,model){const data=new FormData();data.append('file',file);if(model)data.append('model_name',model);const r=await fetch(`${BASE}/predict`,{method:'POST',body:data});const body=await r.json();if(!r.ok)throw new Error(body.detail||'Prediction failed.');return body;}
