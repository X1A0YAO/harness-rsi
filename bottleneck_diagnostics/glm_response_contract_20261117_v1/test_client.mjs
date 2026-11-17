import assert from 'node:assert/strict';import fs from 'node:fs';
import {executorFinalText} from './client-contract.mjs';
const good={status:'completed',answer:'45',response:{contract_version:'glm-responses-final-message-v1',state:'completed',answer:'45',raw_response:{output_text:'Mixed text 45'}}};
assert.equal(executorFinalText(good),'45');
for(const bad of [{status:'completed',answer:'45'},{...good,status:'running'},{...good,answer:'Different 45'},{...good,response:{...good.response,state:'refused'}},{...good,response:{...good.response,contract_version:'old'} }])assert.throws(()=>executorFinalText(bad),/NOT_VERIFIED/);
fs.writeFileSync(new URL('CPU_CLIENT_RESULTS.json',import.meta.url),JSON.stringify({status:'PASS_CLIENT_CONTRACT_CPU',cases:6,legacy_resident_bridge_rejected:true,mixed_top_level_output_ignored:true,new_API_calls:0},null,2),{flag:'wx'});
console.log('PASS6 Executor-side contract checks;old resident bridge rejected');
