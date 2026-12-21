"""Retry model-response sampling during training rollouts."""
import asyncio


class EmptyGenerationError(RuntimeError):
    pass


async def generate_with_retries(server, request):
    for attempt in range(5):
        try:
            result = await server.generate(**request)
            if not result.token_ids:
                raise EmptyGenerationError('Rollout backend returned no tokens')
            return result
        except Exception as error:
            cause = error.as_instanceof_cause() if hasattr(error, 'as_instanceof_cause') else error
            status = getattr(cause, 'status_code', None)
            retryable = (isinstance(cause, (ConnectionError, TimeoutError, EmptyGenerationError))
                         or status in (408, 409, 429) or (status is not None and status >= 500))
            if not retryable or attempt == 4:
                raise
            await asyncio.sleep(min(8, 2 ** attempt))
