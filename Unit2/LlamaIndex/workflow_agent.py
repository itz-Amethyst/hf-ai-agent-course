import random
from llama_index.core.workflow import Context, StartEvent, StopEvent, Workflow, step, Event
from llama_index.utils.workflow import draw_all_possible_flows

class Loopevent(Event):
    loop_output: str

# carry data between steps
class ProcessingEvent(Event):
    intermediate_result : str

class MultiStepWorkflow(Workflow):
    @step
    async def step_one(self, ev: StartEvent | Loopevent) -> ProcessingEvent | Loopevent:
        if random.randint(0, 1) == 0:
            print("Bad thing happened")
            return Loopevent(loop_output="Back to step one.")
        else:
            print("Good thing happened")
            return ProcessingEvent(intermediate_result="First step complete.")

    @step
    async def step_two(self, ev: ProcessingEvent) -> StopEvent:

        final_result = f"Finished processing: {ev.intermediate_result}"
        return StopEvent(result=final_result)


    @step
    async def step_one_with_ctx(self, ev: StartEvent, ctx: Context) -> ProcessingEvent:
        # Process initial data
        await ctx.set("query", "What is the capital of France?")
        return ProcessingEvent(intermediate_result="Step 1 complete")

    @step
    async def step_two_with_ctx(self, ev: ProcessingEvent, ctx: Context) -> StopEvent:
        # Use the intermediate result
        query = await ctx.get("query")
        print(f"Query: {query}") # What is the capital of France?
        final_result = f"Finished processing: {ev.intermediate_result}"
        return StopEvent(result=final_result)


async def main():
    w = MultiStepWorkflow(timeout = 10 , verbose = False)
    result = await w.run()
    print(result)
    draw_all_possible_flows(w, "flow.html")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())

