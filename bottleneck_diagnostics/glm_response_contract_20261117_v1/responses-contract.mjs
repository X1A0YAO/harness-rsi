// GLM Responses boundary v1: never use top-level output_text as an answer fallback.
export const CONTRACT_VERSION='glm-responses-final-message-v1';
export function extractResponse(j){
 const object=j!==null&&typeof j==='object'&&!Array.isArray(j);
 const output=object&&Array.isArray(j.output)?j.output:[];
 const reasoning=output.filter(x=>x&&x.type==='reasoning');
 const metadata={id:object?j.id??null:null,model:object?j.model??null:null,usage:object?j.usage??null:null,provider_status:object?j.status??null:null,incomplete_details:object?j.incomplete_details??null:null,finish_reason:object?j.finish_reason??null:null,top_level_output_text_present:object&&Object.hasOwn(j,'output_text')};
 const result={contract_version:CONTRACT_VERSION,state:'invalid',answer:null,reasoning,metadata,
  // Provider error text may contain echoed request data. Preserve only its presence.
  raw_response:object&&j.error?{...j,error:{present:true,details_omitted:true}}:j};
 const fail=(state,code)=>({...result,state,error_code:code});
 if(!object)return fail('invalid','INVALID_RESPONSE_OBJECT');
 if(j.error)return fail('invalid','PROVIDER_ERROR');
 if(j.status!=='completed')return fail(j.status==='incomplete'?'incomplete':'invalid',j.status==='incomplete'?'RESPONSE_INCOMPLETE':'RESPONSE_NOT_COMPLETED');
 if(j.incomplete_details!=null||['length','max_tokens','max_output_tokens'].includes(j.finish_reason))return fail('incomplete','RESPONSE_TRUNCATED');
 if(!Array.isArray(j.output))return fail('invalid','MISSING_STRUCTURED_OUTPUT');
 const messages=output.filter(x=>x&&x.type==='message');
 if(messages.some(m=>Array.isArray(m.content)&&m.content.some(c=>c?.type==='refusal'))||j.refusal)return fail('refused','RESPONSE_REFUSAL');
 if(messages.length!==1)return fail('invalid',messages.length?'AMBIGUOUS_FINAL_MESSAGES':'MISSING_FINAL_MESSAGE');
 const message=messages[0];
 if(message.role!=='assistant')return fail('invalid','FINAL_ROLE_NOT_ASSISTANT');
 if(message.status!=='completed')return fail(message.status==='incomplete'?'incomplete':'invalid','FINAL_MESSAGE_NOT_COMPLETED');
 if(![undefined,null,'final','final_answer'].includes(message.phase))return fail('invalid','NONFINAL_MESSAGE_PHASE');
 if(['length','max_tokens','max_output_tokens'].includes(message.finish_reason))return fail('incomplete','FINAL_MESSAGE_TRUNCATED');
 if(output.some(x=>!x||!['reasoning','message'].includes(x.type)))return fail('invalid','UNSUPPORTED_OUTPUT_ITEM');
 if(!Array.isArray(message.content)||!message.content.length||message.content.some(c=>!c||c.type!=='output_text'||typeof c.text!=='string'))return fail('invalid','INVALID_FINAL_CONTENT');
 const answer=message.content.map(c=>c.text).join('');
 if(!answer.trim())return fail('invalid','EMPTY_FINAL_MESSAGE');
 metadata.top_level_output_text_disagrees=typeof j.output_text==='string'&&j.output_text!==answer;
 return {...result,state:'completed',answer,error_code:null};
}
export function requireCompletedResponse(j){
 const result=extractResponse(j);
 if(result.state!=='completed'){
  const error=new Error('GLM response contract failed ('+result.error_code+').');
  error.response=result;throw error;
 }
 return result;
}
