; ModuleID = '<string>'
source_filename = "<string>"
target triple = "arm64-apple-darwin25.6.0"

declare void @correction(ptr, ptr, ptr, ptr, i32, i32, float) local_unnamed_addr

declare void @temperature_scale(ptr, ptr, ptr, ptr, i32, i32, float) local_unnamed_addr

declare void @subtract_correction(ptr, ptr, ptr, ptr, i32, i32, float) local_unnamed_addr

declare void @mask_duplicates(ptr, ptr, ptr, ptr, i32, i32, float) local_unnamed_addr

; Function Attrs: mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite)
declare noalias noundef ptr @malloc(i64 noundef) local_unnamed_addr #0

; Function Attrs: mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite)
declare void @free(ptr allocptr nocapture noundef) local_unnamed_addr #1

define void @program(ptr %scores, ptr %p, ptr %ids, ptr %out, i32 %r, i32 %c, float %t) local_unnamed_addr {
  %width = zext i32 %c to i64
  %height = zext i32 %r to i64
  %colbytes = shl nuw nsw i64 %width, 2
  %bytes = mul i64 %colbytes, %height
  %logp = tail call ptr @malloc(i64 %colbytes)
  %a = tail call ptr @malloc(i64 %bytes)
  %b = tail call ptr @malloc(i64 %bytes)
  tail call void @correction(ptr %p, ptr %logp, ptr %logp, ptr %ids, i32 %r, i32 %c, float %t)
  tail call void @temperature_scale(ptr %scores, ptr %a, ptr %logp, ptr %ids, i32 %r, i32 %c, float %t)
  tail call void @subtract_correction(ptr %a, ptr %b, ptr %logp, ptr %ids, i32 %r, i32 %c, float %t)
  tail call void @mask_duplicates(ptr %b, ptr %out, ptr %logp, ptr %ids, i32 %r, i32 %c, float %t)
  tail call void @free(ptr %b)
  tail call void @free(ptr %a)
  tail call void @free(ptr %logp)
  ret void
}

attributes #0 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite) "alloc-family"="malloc" }
attributes #1 = { mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite) "alloc-family"="malloc" }
