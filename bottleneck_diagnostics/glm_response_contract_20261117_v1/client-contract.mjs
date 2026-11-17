// Use on the Executor side before handing text to the unchanged strict parser.
export function executorFinalText(status){
 if(status?.status!=='completed'||status.response?.contract_version!=='glm-responses-final-message-v1'||status.response.state!=='completed'||typeof status.response.answer!=='string'||status.answer!==status.response.answer)throw new Error('EXECUTOR_RESPONSE_CONTRACT_NOT_VERIFIED');
 return status.response.answer;
}
