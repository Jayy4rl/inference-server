import grpc
import chatbot_pb2
import chatbot_pb2_grpc
from concurrent.futures import ThreadPoolExecutor
from main import chat_bot

class Worker(chatbot_pb2_grpc.WorkerServicer):

    def ChatBot(self, request, context):
        prompt = request.prompt
        tokens = request.max_new_tokens

        response = chat_bot(prompt, tokens)

        return chatbot_pb2.ModelResponse(model_response=response)

if __name__ == "__main__":
    server = grpc.server(ThreadPoolExecutor(max_workers=1))
    chatbot_pb2_grpc.add_WorkerServicer_to_server(Worker(), server)
    server.add_insecure_port("localhost:50051")
    server.start()
    server.wait_for_termination()