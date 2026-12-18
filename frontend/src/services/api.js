const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:5000/api'
async function request(path, options={}) {
  const res = await fetch(`${API}${path}`, {headers:{'Content-Type':'application/json'}, ...options})
  const data = await res.json()
  if (!res.ok) throw new Error(data.error || 'Request failed')
  return data
}
export const getOverview=()=>request('/overview')
export const getDataset=()=>request('/dataset')
export const getSchema=()=>request('/feature-schema')
export const trainModels=()=>request('/train',{method:'POST'})
export const predictIndividual=(model,features)=>request('/predict/individual',{method:'POST',body:JSON.stringify({model,features})})
export const predictCombined=(features)=>request('/predict/combined',{method:'POST',body:JSON.stringify({features})})
export const getHistory=()=>request('/history')
export const paperUrl=`${API}/research-paper`
